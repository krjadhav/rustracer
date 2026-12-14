# Rustracter - A Rust path tracer for CPUs and GPUs

When I asked engineers for advice at the gaming company I work at on how to learn more about graphics, they suggested I start by understanding how ray tracing works. So I thought it might be worth decomposing a ray tracer and building it iteratively.

### Profiling the First Render
Ray tracing is always a very intensive activity, and as you play with it, multithreading quickly becomes a necessity. For example, at the very beginning of my raytracer, this image

![The nine-sphere reference scene rendered by rustracer](assets/reference.png)

took about 4.53 seconds to render on my machine. It's 1280x720 pixels, 64 samples per pixel, for an average performance of about 28.77 million rays per second. It's only nine spheres, with no acceleration structures, so it's not that bad, or is it? Let's do some profiling and see what happens.

```sh
cargo run --release -- --backend scalar --spp 64 --output scalar.png
```

My machine is a MacBook Pro with an Apple M3 Max (10 performance cores, 4 efficiency cores, 30 GPU cores) and 36 GB of memory. I used macOS 15.8.2 and nightly Rust 1.102.0 (0d885462f) to build [rustracer v0.8.0](https://github.com/krjadhav/rustracer/tree/757d3c1). The repository selects nightly Rust for portable SIMD.

For each version I took the middle of three render times with the same camera, per-pixel seeds and ten-bounce limit. The timer stops before writing the PNG. The 58,982,400 rays that leave the camera are only part of the story. The [path loop](src/backends/path.rs) counts every ray we trace after a bounce as well.

```text
130,189,985 rays in 4.53 s -> 28.77 Mrays/s

macOS sample, 2 seconds at 1 ms intervals, top of stack
1,540  rustracer::main
  182  __sincosf_stret
    9  dynamic linker stub for __sincosf_stret
```

The interesting part is what we're not doing. We're not using most of our CPU! The [scalar renderer](src/backends/scalar.rs) walks the image one row at a time on a single thread. The compiler inlined the render loop into main, so we can't tell from these samples how much time we're spending hitting spheres.

### Naive multithreading.
The simplest way to add multithreading to our ray tracer is to divide the image and feed each part to a thread. For example, divide the image vertically by the number of threads. This way, each thread will access a completely different region of the image and there will be no conflicts.
Launch all threads at once, join them all, and you're done.

I tried this and the next experiment in a temporary copy of the scalar renderer so we could measure threading separately from SIMD. I split the 720 rows into 14 horizontal bands of up to 52 rows each. Let's see the performance of this approach.

```text
14 fixed bands     130,189,985 rays in 0.51 s -> 257.37 Mrays/s
First run              rows        rays       time
Top band            676–719   3,890,904     147 ms
Last to finish      156–207  11,185,901     505 ms
```

![Measured running time of all fourteen threads, from the top of the image to the bottom](assets/bands.svg)

About half a second, or 257 million rays per second, quite a boost. We're making better use of the CPU during the first part, but by the end most of the threads have finished. What happens here is that the top part of the image runs much faster. Most of those rays go straight into the sky. Further down, a ray can bounce from one sphere to another before it ever sees the sky. We can probably find a better scheme for how to split the work more evenly, but eventually this approach won't scale to more complex images, and will not generalize well to different types of scenes.

### Enter the job system
Instead, we can create many tasks, many more than threads we have, and let the threads choose which tasks they consume. This helps keep the threads busy while there's still work to do, but introduces a little complexity, so let's walk through it.

Let's start by dividing our image into small tiles. The smaller the tile, the less time a thread might have to wait for the other threads to finish their last tile. However, it pays off in cache coherency and reduced overhead to not switch tiles after every pixel or ray. We'll settle for tiles of 1280x1 pixels, which gives us 720 rows.

The interesting part starts with synchronization. Since threads now are going to decide which tiles they consume, you need a way to prevent them from overlapping, or leaving gaps in between.

I think the simplest approach for this is to use an atomic counter. The counter points to the next task to be taken, and every time a thread wants more work, it reads the counter and leaves it incremented for the next thread. Something like

```rust
let next_row = AtomicUsize::new(0);
```

Now the thread routine, assuming each worker returns its rows to the caller.

```rust
loop {
    let y = next_row.fetch_add(1, Ordering::Relaxed);
    if y >= height {
        break;
    }
    finished.push((y, trace_row(y)));
}
```

As simple as it gets. The important part is that we read and increment the counter in a single operation, since doing it in two steps would create race conditions. Once we have our row number, all work is local. We still have to put the rows back in the right order when we join the threads. Can we write them directly into the image instead?

In Rust, Rayon gives us a parallel iterator over non-overlapping pieces of the output buffer. Here's the whole job of splitting up the image and adding up the ray counts, with the inner loop pulled out into `render_row`.

```rust
use rayon::prelude::*;

let rays: u64 = pixels
    .par_chunks_mut(width)
    .enumerate()
    .map(render_row)
    .sum();
```

One thing worth mentioning is that all threads write to the output buffer at the same time, but since tiles don't overlap, neither do the actual regions of memory accessed by the threads. Each row keeps its own ray count. And since we [seed the random number generator](src/backends/mod.rs) with the pixel coordinates, it doesn't matter which thread gets which row.

In theory, if your data is not perfectly aligned, two threads could try to write at the same time to the same line of cache, and if this happened a lot, it could hurt your performance. Here we spend most of the inner loop accumulating the color of a single pixel. We only write it to the output buffer once.

```rust
for _ in 0..cfg.spp {
    let u = (x as f32 + rng.f32_01()) * inv_w;
    let v = (y as f32 + rng.f32_01()) * inv_h;
    let r = camera.ray(u, v, &mut rng);
    col += trace(cfg.scene, r, cfg.max_depth, &mut row_rays, &mut rng,
        |ray| hit_spheres(&soa, ray, MIN_T, MAX_T));
}
col /= cfg.spp as f32;
*px = col.to_array();
```

That's the inner loop of the SIMD backend. For the threading experiment I kept the scalar call to `hit_spheres` in its place.

So, what's the performance gain of all this? Let's see.

```text
Rayon, 14 workers   130,189,985 rays in 0.41 s -> 316.22 Mrays/s
```

We have 11 times the throughput of the single-threaded version, and about 23% more than basic multithreading. Not bad for such a small change. All three versions produced byte-for-byte identical PNGs.

### Intersecting Spheres
Going from one sphere to many spheres is a trivial thing to do. At least if you don't care about performance at all. Just add a vector of spheres, and test them all.

The idea is to do intersection in two parts. First, we find whether the line through our ray intersects the sphere. If it does, we want the closest intersection along the ray that falls between `t_min` and the best hit we've found so far.

Part one is basic geometry. A point `P` is on the surface of the sphere when its distance from the center is equal to the radius. We also know that any point along the ray can be written as `origin + t * direction`. Substituting one into the other, and squaring both sides, gives us

```text
oc = origin - center
(oc + t * direction) · (oc + t * direction) = radius²

a = direction · direction
b = oc · direction
c = oc · oc - radius²

a t² + 2 b t + c = 0
```

Notice the 2 in front of `b`. That's why the square root in the code below is `sqrt(b² - a c)`. If what's under the square root is negative, the line misses the sphere. If it's positive, we have two points to choose from.

![Near and far roots for a ray starting outside a sphere and a ray starting at its center](assets/sphere-roots.svg)

Here's the interesting part of the [scalar intersection code](src/scene.rs).

```rust
let oc = r.orig - s.center;
let a = r.dir.length_squared();
let b = oc.dot(r.dir);
let c = oc.length_squared() - s.radius * s.radius;
let disc = b * b - a * c;
if disc <= 0.0 {
    continue;
}
let sqrt_d = disc.sqrt();
let inv_a = 1.0 / a;
let mut root = (-b - sqrt_d) * inv_a;
if root < t_min || root > best_t {
    root = (-b + sqrt_d) * inv_a;
    if root < t_min || root > best_t {
        continue;
    }
}
```

Why bother with the second root? Imagine a ray that has just entered the glass sphere. The near intersection is behind us or too close to where we started. The far one tells us where the ray leaves the glass.

Once we have `t`, finding the point of intersection and the normal is very straightforward.

```rust
best_t = root;
let pos = r.at(root);
best = Some(Hit {
    pos,
    normal: (pos - s.center) / s.radius,
    id,
});
```

That's all the code we need to remember the closest sphere so far. We also get a possible optimization for free. If the next sphere is behind this one, both of its roots will be larger than `best_t`, so we won't have to compute its normal.

### Intersecting Triangles
Adding triangle intersection is the cornerstone for a lot of interesting functionality (like loading full meshes), and it's actually a very simple thing to do.

What would it take to render this helmet?

| Concept illustration | Rendered by rustracer |
|---|---|
| ![Pale blue helmet concept](assets/helmet.png) | ![The procedural triangle mesh rendered on the GPU](assets/helmet-render.png) |

```sh
cargo run --release -- --scene helmet --backend gpu \
    --width 900 --height 900 --spp 256 --output helmet.png
```

On my M3 Max the GPU traced 309,187,329 rays in 3.96 seconds for the image on the right. That includes GPU setup and readback. Building the mesh and its bounding boxes happens before the timer starts.

The [helmet](src/helmet.rs) is built entirely in Rust. Neither image is an input to the renderer. I started with an ellipsoid, divided the front into panels and pulled their edges back towards the shell to leave a seam. For the round fittings I took a cross section through the center and turned it around an axis. Each pair of neighboring rings gives us a strip of quads, and each quad gives us two triangles.

You can also use `--backend scalar` or `--backend simd`. Both CPU backends use the same [triangle intersection code](src/mesh.rs). The SIMD backend still splits the image into rows with Rayon. Its eight-lane intersection routine is specific to spheres.

There are several possible algorithms for intersecting triangles, with varying degrees of complexity and performance, such as the [Möller–Trumbore intersection algorithm](https://en.wikipedia.org/wiki/M%C3%B6ller%E2%80%93Trumbore_intersection_algorithm). That's the one the helmet uses. To see where the intersection point comes from, I'll start with the algorithm I find most intuitive.

So the idea is to do intersection in two parts. First, we find whether our ray segment intersects the triangle plane, and if it does, then we see if the intersection point lies inside the triangle.

Part one is basic geometry, and can be decomposed in two parts as well. Find the plane defined by the three vertices of the triangle, then intersect the plane with our ray.

```rust
let [a, b, c] = vertices;
let edge0 = b - a;
let edge1 = c - b;
let normal = edge0.cross(edge1).try_normalize()?;
let plane_offset = a.dot(normal);
```

In regular production code, we should handle the case of a degenerate triangle, where the cross product can't be normalized. Here `try_normalize()?` lets us return `None`. We can already see a possible optimization. Since none of the above depends on the ray, we could cache the plane definition, instead of recomputing it for every ray. Not now, anyway.

Now, when a line segment (our ray between `t_min` and `t_max`) crosses a plane, it means that the two end points of it are on different sides of the plane.

![A segment crossing the plane and a segment with both endpoints on the same side](assets/plane.svg)

And we can detect that with little more than a pair of dot products.

```rust
let offset0 = r.at(t_min).dot(normal) - plane_offset;
let offset1 = r.at(t_max).dot(normal) - plane_offset;
if offset0 == offset1 || offset0 * offset1 > 0.0 {
    return None;
}
```

Knowing we cross the plane, we use those same offsets to find the intersection point `p`.

```rust
let t = t_min + (t_max - t_min) * offset0 / (offset0 - offset1);
let p = r.at(t);
```

To find out if the point is actually inside the triangle, we're taking the vector that goes from each vertex to the intersection point, and taking the cross product with the edge that comes out of that same vertex.

![Inside the triangle all three signs agree. Outside, the sign at edge AB changes.](assets/edges.svg)

If we're consistent with our winding order, the three cross products for an interior point will all point in the same direction as the plane normal. We can even accept points on an edge by allowing a zero dot product.

```rust
let edge2 = a - c;
for (v, edge) in [(a, edge0), (b, edge1), (c, edge2)] {
    if edge.cross(p - v).dot(normal) < 0.0 {
        return None;
    }
}
Some((t, p, normal))
```

That's it. So fear the triangle no more!

Going from one triangle to many triangles is a trivial thing to do. At least if you don't care about performance at all. Just add a vector of triangles, and test them all.

```rust
let mut closest = t_max;
let mut hit = None;
for tri in triangles {
    if let Some((t, p, normal)) = intersect(r, tri, t_min, closest) {
        closest = t;
        hit = Some((t, p, normal));
    }
}
```

What if we wanted to load a model instead of building it in code? While there are many model formats that can serve that purpose, glTF 2.0 would let us keep the mesh data separate from the nodes that position it in the scene. Take the two circular fittings on either side of the helmet. If they use the same mesh, we can keep a single copy of the triangles and give each fitting its own transform.

The [scene structure in rustracer](src/scene.rs) is simpler. In the reference scene, the index of the sphere we hit tells us which material to use. In the helmet scene, each triangle stores a material index and three vertex normals. We use the barycentric coordinates of the hit to interpolate those normals, so the dome looks smooth even though every triangle is flat.

### Initial Profiling
Back in the nine-sphere scene, the first obvious problem is that we are not using any kind of acceleration structure. Even a ray that misses everything has to test every sphere. At 130,189,985 rays per frame and nine spheres per ray, that's 1,171,709,865 trips through the scalar intersection loop.

Taking a first look at the profiler, I wanted to see what the threads were doing in the [SIMD renderer](src/backends/simd.rs). I used a larger image for this capture so the workers would have enough to do for the full two seconds.

```text
2560x1440 @ 128 samples per pixel, 14 Rayon workers
macOS sample, 2 seconds at 1 ms intervals, top of stack across threads
16,788  Rayon worker running the SIMD render loop
 1,288  __psynch_cvwait (main thread)
 1,202  __sincosf_stret
    42  dynamic linker stub for __sincosf_stret
```

The main thread is waiting while the workers render the image. The samples include both intersection and scattering in the same loop. To see what vectorizing the intersection buys us, we can time the whole frame and compare it with the scalar version that also uses Rayon.

### Acceleration Structure
Also, if we were testing every triangle for every pixel of the image, even if there's nothing even close, that would be another huge waste. Adding an axis-aligned bounding box (AABB) around the helmet should speed up the empty pixels immensely. A ray that misses the box can't possibly hit the helmet.

One of the simplest acceleration structures I can think of is a binary tree of AABBs. Once we have AABBs for simple culling, sticking them in a tree should be pretty easy.

A few things are worth mentioning. In the [helmet BVH](src/mesh.rs), we pick the longest axis of the box, split the triangles at the median of their centroids along that axis, and send half of them to each branch of the node. We stop when we have six or fewer triangles. There are smarter sorting strategies using the surface area heuristic, but I wanted to have the simplest system working first.

Imagine a ray that hits the visor. We first test the box around the whole helmet. We visit the children in the order they're stored. Each node tells us where the next branch starts, so a miss lets us skip all its children in one step. If we hit the visor at `t = 3` and the other box starts at `t = 5`, we're done. We can skip that entire branch, no matter how many triangles are in it.

For the nine spheres we have right now, we can try something simpler. We can keep the loop and do several of the tests at once.

### Simple SIMD
We're doing the same operations on all the spheres, so it looks like this code can be vectorized using SIMD. Here's the vectorized version of the root calculation.

```rust
let b = oc_x * dir_x + oc_y * dir_y + oc_z * dir_z;
let c = oc_x * oc_x + oc_y * oc_y + oc_z * oc_z - F32s::from_slice(&soa.sq_radius[base..]);
let disc = b * b - c * a_v;
let has_disc = disc.simd_gt(zero);
let sqrt_d = disc.simd_max(zero).sqrt();
let root1 = (-b - sqrt_d) * inv_a;
let root2 = (-b + sqrt_d) * inv_a;
```

Instead of keeping the x, y and z coordinates of each sphere together, we keep all the x coordinates together, all the y coordinates together, and so on. That way we can load eight of them at once into a Rust `f32x8`. Each lane keeps its closest hit, and at the end we pick the closest of those.

Now, how does this code perform? Back to our original image, with 64 samples per pixel.

```text
Rayon + scalar    130,189,985 rays in 0.41 s -> 316.22 Mrays/s
Rayon + SIMD      130,189,976 rays in 0.70 s -> 186.69 Mrays/s
```

Which is... slower. The SIMD backend is 6.5 times as fast as the single-threaded version, but the scalar loop with the same 14 workers wins all three runs. With nine spheres we fill the first eight lanes and use just one lane of the second batch. We still have to do the arithmetic for both batches and pick the closest hit at the end.

#### Fixing Correctness

Let's examine first the scalar version of the code, and then see how to turn that into proper vector code. I also wrote some tests in a temporary copy to verify the handling of edge cases.

Take a sphere of radius 1 centered at the origin. Start at `(-3, 0, 0)` and shoot a ray in the direction `(1, 0, 0)`. We enter the sphere at `t = 2` and leave it at `t = 4`. What happens if we move the beginning of our interval to exactly 2?

| Ray along +x | Allowed interval | Scalar result | SIMD result |
|---|---|---|---|
| From (−3, 0, 0) | 0.001 to 10 | t = 2 | t = 2 |
| From the center | 0.001 to 10 | t = 1 | t = 1 |
| Tangent from (−3, 1, 0) | 0.001 to 10 | Miss | Miss |
| From (−3, 0, 0) | 2 to 10 | t = 2 | t = 4 |
| From (−3, 0, 0) | 0.001 to 2 | t = 2 | Miss |
| From (−3, 2, 0) | 0.001 to 10 | Miss | Miss |

The interesting part is in the fourth and fifth rows. The scalar version discards a root if it's smaller than `t_min` or larger than `best_t`. That leaves both ends of the interval in. Now look at the comparisons in the SIMD version.

```rust
let ok1 = has_disc & root1.simd_gt(t_min_v) & root1.simd_lt(hit_t);
let ok2 = has_disc & root2.simd_gt(t_min_v) & root2.simd_lt(hit_t) & !ok1;
let root = ok1.select(root1, root2);
let ok = ok1 | ok2;
hit_t = ok.select(root, hit_t);
hit_id = ok.select(iota + Simd::splat(base as i32), hit_id);
```

Both comparisons are strict. With `t_min = 2`, we throw away the near root and keep the far one. With `t_max = 2`, neither root makes it through. That explains these two tests. It doesn't tell us which paths account for the nine-ray difference in the full render.

### Correct SIMD

The first problem with vectorizing this code is that some of the rays would have us taking the square root of a negative number. In the scalar loop we just skip that sphere. In the SIMD loop we still want to keep going with the other lanes.

```rust
let has_disc = disc.simd_gt(zero);
let sqrt_d = disc.simd_max(zero).sqrt();
```

The second line makes the square root safe for negative discriminants. The first one remembers which results we can actually use. Without it, clamping the discriminant to zero would turn a miss into what looks like a tangent hit.

To make the interval tests agree with the scalar version we'd have to change both comparisons, and there's one more place to look. Here's how we pick the closest hit once we've gone through all the spheres.

```rust
let mut best_t = t_max;
let mut best_id: i32 = -1;
for lane in 0..LANES {
    let id = hit_id[lane];
    let t = hit_t[lane];
    if id >= 0 && (id as usize) < soa.count && t < best_t {
        best_t = t;
        best_id = id;
    }
}
```

Even if we let a hit at `t_max` through the first two comparisons, we'd lose it again at `t < best_t`. And if two different spheres give us exactly the same distance, the scalar loop keeps the last one it visits. To reproduce that behavior we'd need to break ties by sphere index as well. The table above describes the code as it stands.

### A new algorithm

Now back to that first branch in the triangle example. In the old algorithm, we first checked the intersection of the ray with the triangle's plane, and then figured out if the intersection point was inside or outside the triangle. In the new algorithm, we take advantage of the fact that the ray origin, together with each of the triangle's edges, defines a new plane.

![Side views of the cone from the ray origin through the triangle. The green ray stays between the boundaries and the red ray crosses outside.](assets/edge-plane.svg)

If we are consistent in how we define the edges (all three using the same winding direction in the triangle), a ray through the interior will give us the same sign for all three dot products. Here's what that would look like for a two-sided triangle.

```rust
let h0 = a - r.orig;
let h1 = b - r.orig;
let h2 = c - r.orig;
let s0 = h0.cross(h1).dot(r.dir);
let s1 = h1.cross(h2).dot(r.dir);
let s2 = h2.cross(h0).dot(r.dir);

let positive = s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0;
let negative = s0 <= 0.0 && s1 <= 0.0 && s2 <= 0.0;
if !positive && !negative {
    return None;
}
```

The next thing we can do is simplify the computation of `t`. We already have `a - r.orig` from before. Substituting the ray equation into the plane equation gives us

```rust
let denom = normal.dot(r.dir);
if denom == 0.0 {
    return None;
}
let t = normal.dot(h0) / denom;
if t < t_min || t > t_max {
    return None;
}
Some((t, r.at(t), normal))
```

Notice that the direction doesn't have to be normalized. This comes in handy when you have meshes with scaled transforms. Imagine a fitting on the helmet that we've scaled up by a factor of two. To intersect it in its own coordinates, we divide both the ray origin and direction by two.

![A world hit at 7 stays at 7 with the half-length direction. Renormalizing it would give 3.5 and incorrectly put it ahead of a hit at 5.](assets/scale.svg)

If we normalize that shorter direction, we have to rescale `t` accordingly when we transform the collision info back into world coordinates. Otherwise, entire objects can disappear. In this case the fitting at 7 would appear to be closer than the one at 5.

#### Even faster AABBs

One thing worth mentioning is that the direction of the ray doesn't change as we walk down the tree. Instead of dividing by each component for each tree node, we can compute the inverse direction once at the top of the tree, and pass it down to the nodes.

```rust
let t1 = (box_min - r.orig) * inv_dir;
let t2 = (box_max - r.orig) * inv_dir;
```

This is the usual algorithm of finding the intersection interval. On each axis we take the smaller of the two distances to enter the box, and the larger one to leave it. We can't be inside the box until we've entered all three intervals, and we're out as soon as we leave any one of them.

While that code seems to do a good job in general, it doesn't handle the edge cases properly. When the ray's origin coincides with one of the boundaries of the box, and the ray's direction is parallel to that plane, we have `0 * infinity = NaN`. If the box has zero size in the direction perpendicular to the plane, this NaN will propagate to both `t1` and `t2`.

The simplest way around it in scalar code is to handle the parallel case before multiplying. If the origin is outside the slab, we miss. Otherwise that axis places no restriction on the interval.

```rust
let (mut enter, mut leave) = (t_min, t_max);
for i in 0..3 {
    if r.dir[i] == 0.0 {
        if r.orig[i] < box_min[i] || r.orig[i] > box_max[i] {
            return None;
        }
        continue;
    }
    let a = (box_min[i] - r.orig[i]) * inv_dir[i];
    let b = (box_max[i] - r.orig[i]) * inv_dir[i];
    enter = enter.max(a.min(b));
    leave = leave.min(a.max(b));
    if leave < enter {
        return None;
    }
}
Some(enter)
```

### The SIMD Triangle
There are four things we can trivially vectorize in that code. Computing the differences between the vertices and the ray origin, the cross products, the dot products, and the comparisons against zero.

We can do a little better by pre-packing the vertices and edges in the constructor. For the triangle above, we could put one edge in each of three lanes. That would be a separate experiment. For the spheres we already have, we put one sphere in each of eight lanes. Here's how we [pack the data](src/backends/simd.rs) before starting the actual render.

```rust
for (i, s) in scene.spheres.iter().enumerate() {
    soa.cx[i] = s.center.x;
    soa.cy[i] = s.center.y;
    soa.cz[i] = s.center.z;
    soa.sq_radius[i] = s.radius * s.radius;
    soa.inv_radius[i] = 1.0 / s.radius;
}
```

```text
Lane           0   1   2   3   4   5   6   7
First batch    0   1   2   3   4   5   6   7
Second batch   8   –   –   –   –   –   –   –
```

Lane zero has to remember which of spheres 0 and 8 is closer. The other seven lanes have only one real sphere each. That's why we keep the original sphere count around even after rounding the length of the arrays up to a multiple of eight.

### Following the next ray
Up to now we've been trying to make each intersection cheaper. What happens if we do fewer of them?

When we hit a diffuse sphere we pick a new direction around the normal. For metal we start with the reflected direction and perturb it according to the roughness. For glass we choose between reflection and refraction. In each case we keep track of how much of the light from the next hit will make it back to the camera.

```rust
throughput *= attenuation;
if depth >= 2 {
    let survival = throughput.max_element().min(1.0);
    if rng.f32_01() >= survival {
        break;
    }
    throughput /= survival;
}
ray = scattered;
```

This is Russian roulette. Suppose a path has a quarter of its weight left in each channel. We keep going one time in four, and when we do, we multiply its weight by four. On average we get back the same contribution. We start doing this on the third scatter.

So, did it work? I took the scalar renderer, removed just the `if depth >= 2` block in a temporary copy, and ran both versions three more times, alternating between them.

```text
1280x720 @ 64 samples per pixel, maximum depth 10
                     Rays per frame     Run 1    Run 2    Run 3
Without roulette        136,740,708    4.73 s   4.79 s   4.80 s
With roulette           130,189,985    4.57 s   4.57 s   4.63 s
```

That's 6,550,723 fewer rays for the same number of camera samples. The median frame time went down by about 4.6%. There's a catch, though. The paths we keep now carry more weight, so to find out how long it takes to get the same amount of noise we'd have to compare the images against a converged reference.

### On the GPU
The simplest thing to do here is to give each pixel to a separate invocation of the [compute shader](src/shaders/pathtrace.wgsl). The shader groups them in blocks of 8x8. Each invocation traces all the samples for its pixel, writes the color and adds its ray count to the total.

The interesting part starts with synchronization again. Each invocation has its own pixel, but there's only one ray counter for the whole image. The shader keeps a local count until it's finished with the pixel.

```wgsl
pixels[gid.y * width + gid.x] = vec4f(col, 1.0);
atomicAdd(&ray_counter.count, ray_count);
```

Remember the atomic counter from the job system? Here we're using it to count work we've already done. We only need 921,600 atomic additions for the whole image, even though we're tracing more than 130 million rays.

| Scalar | SIMD | GPU |
|---|---|---|
| ![Single-threaded render](assets/reference.png) | ![Eight-lane CPU render](assets/simd.png) | ![Compute shader render](assets/gpu.png) |

So, did it work? Here are all three runs, including [GPU setup and readback](src/backends/gpu.rs).

```text
Run 1    130,190,003 rays in 0.17 s ->  760.13 Mrays/s
Run 2    130,190,003 rays in 0.06 s -> 2043.41 Mrays/s
Run 3    130,190,003 rays in 0.06 s -> 2062.73 Mrays/s
```

The first run took almost three times as long as the other two. Even that run finished before the fastest CPU version. To try the three backends on your machine, run this from the project directory with a wgpu-compatible GPU.

```sh
scripts/bench.sh 1280 720 64
```

### Dispersion through glass
Going back to that second intersection with the glass sphere, what happens if we let the angle at which the ray leaves depend on the wavelength of the light?

![Color fringes through a glass sphere between two metal spheres](assets/spectral_dispersion.png)

In the [spectral renderer](src/spectral.rs), each ray carries one wavelength. We spread the samples for each pixel across 380–780 nm. The glass bends blue light more than red light, and the prism scene exaggerates the difference so we can see it.

```sh
cargo run --release --features spectral -- \
    --backend scalar --scene prism --spectral --spp 256 \
    --output dispersion.png
```

Here's the interesting part of the [glass material](src/spectral.rs).

```rust
fn ri_at(mat: &Material, lambda_nm: f32) -> f32 {
    mat.ri + CAUCHY_B / (lambda_nm * lambda_nm)
}
```

For the glass in this scene, `mat.ri` is 1.5 and `CAUCHY_B` is 12,000 nm². At 400 nm that gives us 1.575, and at 700 nm about 1.524. The sphere hasn't moved, and we're using the very same intersection code. It's the direction of the next ray that changes.

One thing worth mentioning is how we choose the wavelength. With 256 samples per pixel we divide the interval from 380 to 780 nm into 256 equal parts and pick a random wavelength inside each part.

```rust
let lambda = LAMBDA_MIN + span * (s as f32 + rng.f32_01()) / cfg.spp as f32;
```

That wavelength stays with the ray through every bounce. When we get back to the camera, we weight the light by the CIE color matching functions, average the samples in XYZ and convert the result to linear RGB.

Inspired by Aras Pranckevičius’s [Daily Pathtracer series](https://aras-p.info/blog/2018/03/28/Daily-Pathtracer-Part-0-Intro/).

[MIT License](LICENSE)
