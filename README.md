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

About half a second, or 257 million rays per second, quite a boost. We're making better use of the CPU during the first part, but by the end most of the threads have finished. What happens here is that the top part of the image runs much faster. Most of those rays go straight into the sky. Further down, a ray can bounce from one sphere to another before it ever sees the sky. We can probably find a better scheme for how to split the work more evenly, but eventually this approach won't scale to more complex images, and will not generalize well to different types of scenes.

### Enter the job system
Instead, we can create many tasks, many more than threads we have, and let the threads choose which tasks they consume. This helps keep the threads busy while there's still work to do, but introduces a little complexity, so let's walk through it.

Let's start by dividing our image into small tiles. The smaller the tile, the less time a thread might have to wait for the other threads to finish their last tile. However, it pays off in cache coherency and reduced overhead to not switch tiles after every pixel or ray. We'll settle for tiles of 1280x1 pixels, which gives us 720 rows.

The interesting part starts with synchronization. Since threads now are going to decide which tiles they consume, you need a way to prevent them from overlapping, or leaving gaps in between.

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

So, what's the performance gain of all this? Let's see.

```text
Rayon, 14 workers   130,189,985 rays in 0.41 s -> 316.22 Mrays/s
```

We have 11 times the throughput of the single-threaded version, and about 23% more than basic multithreading. Not bad for such a small change. All three versions produced byte-for-byte identical PNGs.

### Intersecting Spheres
Going from one sphere to many spheres is a trivial thing to do. At least if you don't care about performance at all. Just add a vector of spheres, and test them all.

The idea is to do intersection in two parts. First, we find whether the line through our ray intersects the sphere. If it does, we want the closest intersection along the ray that falls between `t_min` and the best hit we've found so far.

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

### Initial Profiling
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

### On the GPU
The simplest thing to do here is to give each pixel to a separate invocation of the [compute shader](src/shaders/pathtrace.wgsl). The shader groups them in blocks of 8x8. Each invocation traces all the samples for its pixel, writes the color and adds its ray count to the total.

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

Inspired by Aras Pranckevičius’s [Daily Pathtracer series](https://aras-p.info/blog/2018/03/28/Daily-Pathtracer-Part-0-Intro/).

[MIT License](LICENSE)
