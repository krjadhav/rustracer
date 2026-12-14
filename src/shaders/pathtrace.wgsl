// Path tracer compute shader. Mirrors the scalar backend's algorithm:
// same scene layout, same xorshift32 RNG, same scatter rules.

struct Sphere {
    center: vec3f,
    radius: f32,
}

struct Material {
    albedo: vec4f,
    emissive: vec4f,
    kind: u32, // 0 = lambert, 1 = metal, 2 = dielectric
    roughness: f32,
    ri: f32,
    pad0: f32,
}

struct Params {
    origin: vec4f,      // xyz = origin, w = lens_radius
    lower_left: vec4f,
    horizontal: vec4f,
    vertical: vec4f,
    u_axis: vec4f,
    v_axis: vec4f,
    dims: vec4u,        // width, height, spp, max_depth
    counts: vec4u,      // sphere_count, node_count, unused x2
}

struct RayCounter {
    count: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> spheres: array<Sphere>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var<storage, read_write> pixels: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> ray_counter: RayCounter;

const MIN_T: f32 = 0.001;
const MAX_T: f32 = 1.0e7;

struct Ray {
    orig: vec3f,
    dir: vec3f,
}

struct Hit {
    pos: vec3f,
    normal: vec3f,
    id: u32,
}

fn xorshift32(state: ptr<function, u32>) -> u32 {
    var x = *state;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 15u;
    *state = x;
    return x;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    return f32(xorshift32(state) & 0xFFFFFFu) / 16777216.0;
}

fn rand_in_unit_disk(state: ptr<function, u32>) -> vec3f {
    var p: vec3f;
    loop {
        p = 2.0 * vec3f(rand01(state), rand01(state), 0.0) - vec3f(1.0, 1.0, 0.0);
        if (dot(p, p) < 1.0) {
            break;
        }
    }
    return p;
}

fn rand_in_unit_sphere(state: ptr<function, u32>) -> vec3f {
    var p: vec3f;
    loop {
        p = 2.0 * vec3f(rand01(state), rand01(state), rand01(state)) - vec3f(1.0);
        if (dot(p, p) < 1.0) {
            break;
        }
    }
    return p;
}

fn rand_unit_vector(state: ptr<function, u32>) -> vec3f {
    let z = rand01(state) * 2.0 - 1.0;
    let a = rand01(state) * 2.0 * 3.14159265358979;
    let r = sqrt(1.0 - z * z);
    return vec3f(r * cos(a), r * sin(a), z);
}

fn pixel_seed(x: u32, y: u32) -> u32 {
    return ((x + y * 9781u) * 747796405u) | 1u;
}

fn camera_ray(s: f32, t: f32, state: ptr<function, u32>) -> Ray {
    let lens_radius = params.origin.w;
    let rd = lens_radius * rand_in_unit_disk(state);
    let offset = params.u_axis.xyz * rd.x + params.v_axis.xyz * rd.y;
    let dir = params.lower_left.xyz + s * params.horizontal.xyz + t * params.vertical.xyz
        - params.origin.xyz - offset;
    var ray: Ray;
    ray.orig = params.origin.xyz + offset;
    ray.dir = normalize(dir);
    return ray;
}

// Depth-first nodes and triangles use the same layout as mesh_bytes in gpu.rs.
struct Node {
    low: vec3f, skip: u32,
    high: vec3f, first: u32,
    count: u32, // padded to a 48 byte stride
}

struct Triangle {
    a: vec3f, material: u32,
    ab: vec3f,
    ac: vec3f,
    na: vec3f,
    nb: vec3f,
    nc: vec3f,
}

@group(0) @binding(5) var<storage, read> nodes: array<Node>;
@group(0) @binding(6) var<storage, read> triangles: array<Triangle>;

fn hit_mesh(ray: Ray, rec: ptr<function, Hit>) -> bool {
    var closest = MAX_T;
    var i = 0u;
    let parallel = ray.dir == vec3f(0.0);
    let inv = 1.0 / select(ray.dir, vec3f(1.0), parallel);
    while (i < params.counts.y) {
        let node = nodes[i];
        let t0 = (node.low - ray.orig) * inv;
        let t1 = (node.high - ray.orig) * inv;
        let lo = select(min(t0, t1), vec3f(MIN_T), parallel);
        let hi = select(max(t0, t1), vec3f(closest), parallel);
        let outside = (ray.orig < node.low) | (ray.orig > node.high);
        let enter = max(MIN_T, max(lo.x, max(lo.y, lo.z)));
        let leave = min(closest, min(hi.x, min(hi.y, hi.z)));
        if (any(parallel & outside) || leave < enter) {
            i = node.skip;
            continue;
        }
        i++;
        for (var j = node.first; j < node.first + node.count; j++) {
            let tri = triangles[j];
            let p = cross(ray.dir, tri.ac);
            let det = dot(tri.ab, p);
            if (abs(det) < 1e-10) { continue; }
            let delta = ray.orig - tri.a;
            let u = dot(delta, p) / det;
            if (u < 0.0 || u > 1.0) { continue; }
            let q = cross(delta, tri.ab);
            let v = dot(ray.dir, q) / det;
            if (v < 0.0 || u + v > 1.0) { continue; }
            let t = dot(tri.ac, q) / det;
            if (t < MIN_T || t >= closest) { continue; }
            closest = t;
            let n = normalize(tri.na * (1.0 - u - v) + tri.nb * u + tri.nc * v);
            rec.normal = select(n, -n, dot(n, ray.dir) > 0.0);
            rec.pos = ray.orig + t * ray.dir;
            rec.id = tri.material;
        }
    }
    return closest < MAX_T;
}

fn hit_world(ray: Ray, rec: ptr<function, Hit>) -> bool {
    if (params.counts.y > 0u) { return hit_mesh(ray, rec); }
    var best_t = MAX_T;
    var best_id = 0u;
    var found = false;
    let count = params.counts.x;
    for (var i = 0u; i < count; i++) {
        let s = spheres[i];
        let oc = ray.orig - s.center;
        let a = dot(ray.dir, ray.dir);
        let b = dot(oc, ray.dir);
        let c = dot(oc, oc) - s.radius * s.radius;
        let disc = b * b - a * c;
        if (disc <= 0.0) {
            continue;
        }
        let sqrt_d = sqrt(disc);
        let inv_a = 1.0 / a;
        var root = (-b - sqrt_d) * inv_a;
        if (root < MIN_T || root > best_t) {
            root = (-b + sqrt_d) * inv_a;
            if (root < MIN_T || root > best_t) {
                continue;
            }
        }
        best_t = root;
        best_id = i;
        found = true;
    }
    if (!found) {
        return false;
    }
    let s = spheres[best_id];
    let pos = ray.orig + ray.dir * best_t;
    rec.pos = pos;
    rec.normal = (pos - s.center) / s.radius;
    rec.id = best_id;
    return true;
}

fn reflect_dir(v: vec3f, n: vec3f) -> vec3f {
    return v - 2.0 * dot(v, n) * n;
}

fn refract_dir(v: vec3f, n: vec3f, ni_over_nt: f32) -> vec3f {
    // Returns zero vector on total internal reflection; caller checks dot==0.
    let uv = normalize(v);
    let dt = dot(uv, n);
    let discriminant = 1.0 - ni_over_nt * ni_over_nt * (1.0 - dt * dt);
    if (discriminant > 0.0) {
        return ni_over_nt * (uv - n * dt) - n * sqrt(discriminant);
    }
    return vec3f(0.0);
}

fn schlick(cosine: f32, ri: f32) -> f32 {
    let r0 = ((1.0 - ri) / (1.0 + ri)) * ((1.0 - ri) / (1.0 + ri));
    return r0 + (1.0 - r0) * pow(1.0 - cosine, 5.0);
}

fn scatter(
    mat: Material,
    r_in: Ray,
    rec: Hit,
    state: ptr<function, u32>,
    attenuation: ptr<function, vec3f>,
    scattered: ptr<function, Ray>,
) -> bool {
    if (mat.kind == 0u) {
        let diffuse_target = rec.pos + rec.normal + rand_unit_vector(state);
        scattered.orig = rec.pos;
        scattered.dir = normalize(diffuse_target - rec.pos);
        *attenuation = mat.albedo.rgb;
        return true;
    }
    if (mat.kind == 1u) {
        let refl = reflect_dir(r_in.dir, rec.normal);
        let dir = normalize(refl + mat.roughness * rand_in_unit_sphere(state));
        if (dot(dir, rec.normal) > 0.0) {
            scattered.orig = rec.pos;
            scattered.dir = dir;
            *attenuation = mat.albedo.rgb;
            return true;
        }
        return false;
    }
    // dielectric
    var outward_n: vec3f;
    var nint: f32;
    var cosine: f32;
    if (dot(r_in.dir, rec.normal) > 0.0) {
        outward_n = -rec.normal;
        nint = mat.ri;
        cosine = mat.ri * dot(r_in.dir, rec.normal);
    } else {
        outward_n = rec.normal;
        nint = 1.0 / mat.ri;
        cosine = -dot(r_in.dir, rec.normal);
    }
    let refl = reflect_dir(r_in.dir, rec.normal);
    let refr = refract_dir(r_in.dir, outward_n, nint);
    var refl_prob = 1.0;
    if (dot(refr, refr) > 0.0) {
        refl_prob = schlick(cosine, mat.ri);
    }
    scattered.orig = rec.pos;
    if (rand01(state) < refl_prob) {
        scattered.dir = normalize(refl);
    } else {
        scattered.dir = normalize(refr);
    }
    *attenuation = vec3f(1.0);
    return true;
}

fn sky(dir: vec3f) -> vec3f {
    let t = 0.5 * (dir.y + 1.0);
    return ((1.0 - t) * vec3f(1.0) + t * vec3f(0.5, 0.7, 1.0)) * 0.3;
}

fn trace(primary: Ray, state: ptr<function, u32>, ray_count: ptr<function, u32>) -> vec3f {
    var radiance = vec3f(0.0);
    var throughput = vec3f(1.0);
    var ray = primary;
    var depth = 0u;
    loop {
        *ray_count += 1u;
        var rec: Hit;
        if (!hit_world(ray, &rec)) {
            radiance += throughput * sky(ray.dir);
            break;
        }
        let mat = materials[rec.id];
        radiance += throughput * mat.emissive.rgb;
        if (depth == params.dims.w) { break; }
        var attenuation: vec3f;
        var scattered: Ray;
        if (!scatter(mat, ray, rec, state, &attenuation, &scattered)) { break; }
        throughput *= attenuation;
        depth++;
        if (depth >= 3u) {
            let survival = min(1.0, max(throughput.r, max(throughput.g, throughput.b)));
            if (rand01(state) >= survival) { break; }
            throughput /= survival;
        }
        ray = scattered;
    }
    return radiance;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let width = params.dims.x;
    let height = params.dims.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    var state = pixel_seed(gid.x, gid.y);
    var ray_count = 0u;
    var col = vec3f(0.0);
    let spp = params.dims.z;
    for (var s = 0u; s < spp; s++) {
        let u = (f32(gid.x) + rand01(&state)) / f32(width);
        let v = (f32(gid.y) + rand01(&state)) / f32(height);
        let ray = camera_ray(u, v, &state);
        col += trace(ray, &state, &ray_count);
    }
    col /= f32(spp);
    pixels[gid.y * width + gid.x] = vec4f(col, 1.0);
    atomicAdd(&ray_counter.count, ray_count);
}
