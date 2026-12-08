//! SIMD backend: SoA sphere data, batched hit-test over 8 spheres at a
//! time with `std::simd` (portable_simd), multithreaded via rayon.
//! Scatter logic stays scalar per ray; only the hit-test is vectorized.

use crate::backends::{RenderConfig, RenderOutput, pixel_seed};
use crate::scene::{
    Hit, MAX_T, MIN_T, Material, MaterialKind, Ray, Rng, Scene, refract, schlick, sky,
};
use glam::Vec3;
use rayon::prelude::*;
use std::simd::StdFloat;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
use std::simd::{Select, Simd, f32x8};

const LANES: usize = 8;
type F32s = f32x8;

/// Sphere data in structure-of-arrays layout, padded to a lane multiple.
/// Padding lanes may compute garbage; they are ignored during selection.
struct SpheresSoA {
    cx: Vec<f32>,
    cy: Vec<f32>,
    cz: Vec<f32>,
    sq_radius: Vec<f32>,
    inv_radius: Vec<f32>,
    count: usize,
}

impl SpheresSoA {
    fn new(scene: &Scene) -> Self {
        let count = scene.spheres.len();
        let padded = count.next_multiple_of(LANES);
        let mut soa = SpheresSoA {
            cx: vec![0.0; padded],
            cy: vec![0.0; padded],
            cz: vec![0.0; padded],
            sq_radius: vec![0.0; padded],
            inv_radius: vec![0.0; padded],
            count,
        };
        for (i, s) in scene.spheres.iter().enumerate() {
            soa.cx[i] = s.center.x;
            soa.cy[i] = s.center.y;
            soa.cz[i] = s.center.z;
            soa.sq_radius[i] = s.radius * s.radius;
            soa.inv_radius[i] = 1.0 / s.radius;
        }
        soa
    }
}

#[inline(always)]
fn hit_spheres(soa: &SpheresSoA, r: &Ray, t_min: f32, t_max: f32) -> Option<Hit> {
    let orig_x = F32s::splat(r.orig.x);
    let orig_y = F32s::splat(r.orig.y);
    let orig_z = F32s::splat(r.orig.z);
    let dir_x = F32s::splat(r.dir.x);
    let dir_y = F32s::splat(r.dir.y);
    let dir_z = F32s::splat(r.dir.z);
    let a = r.dir.length_squared();
    let a_v = F32s::splat(a);
    let inv_a = F32s::splat(1.0 / a);
    let zero = F32s::splat(0.0);
    let t_min_v = F32s::splat(t_min);

    let mut hit_t = F32s::splat(t_max);
    let mut hit_id = Simd::<i32, LANES>::splat(-1);
    let iota = Simd::<i32, LANES>::from_array(std::array::from_fn(|i| i as i32));

    for base in (0..soa.cx.len()).step_by(LANES) {
        let oc_x = orig_x - F32s::from_slice(&soa.cx[base..]);
        let oc_y = orig_y - F32s::from_slice(&soa.cy[base..]);
        let oc_z = orig_z - F32s::from_slice(&soa.cz[base..]);
        let b = oc_x * dir_x + oc_y * dir_y + oc_z * dir_z;
        let c = oc_x * oc_x + oc_y * oc_y + oc_z * oc_z - F32s::from_slice(&soa.sq_radius[base..]);
        let disc = b * b - c * a_v;
        let has_disc = disc.simd_gt(zero);
        let sqrt_d = disc.simd_max(zero).sqrt();
        let root1 = (-b - sqrt_d) * inv_a;
        let root2 = (-b + sqrt_d) * inv_a;
        let ok1 = has_disc & root1.simd_gt(t_min_v) & root1.simd_lt(hit_t);
        let ok2 = has_disc & root2.simd_gt(t_min_v) & root2.simd_lt(hit_t) & !ok1;
        let root = ok1.select(root1, root2);
        let ok = ok1 | ok2;
        hit_t = ok.select(root, hit_t);
        hit_id = ok.select(iota + Simd::splat(base as i32), hit_id);
    }

    // Horizontal min over lanes. Each lane slot tracks the best hit among
    // the spheres that mapped to it across chunks; padding lanes can hold
    // ids >= count and are ignored.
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
    if best_id < 0 {
        return None;
    }
    let id = best_id as usize;
    let pos = r.at(best_t);
    let s = &soa.inv_radius[id];
    let center = Vec3::new(soa.cx[id], soa.cy[id], soa.cz[id]);
    Some(Hit {
        pos,
        normal: (pos - center) * *s,
        id,
    })
}

#[inline(always)]
fn scatter(mat: &Material, r_in: &Ray, rec: &Hit, rng: &mut Rng) -> Option<(Vec3, Ray)> {
    match mat.kind {
        MaterialKind::Lambert => {
            let target = rec.pos + rec.normal + rng.unit_vector();
            let scattered = Ray {
                orig: rec.pos,
                dir: (target - rec.pos).normalize(),
            };
            Some((mat.albedo, scattered))
        }
        MaterialKind::Metal => {
            let refl = r_in.dir - 2.0 * r_in.dir.dot(rec.normal) * rec.normal;
            let dir = (refl + mat.roughness * rng.in_unit_sphere()).normalize();
            if dir.dot(rec.normal) > 0.0 {
                Some((mat.albedo, Ray { orig: rec.pos, dir }))
            } else {
                None
            }
        }
        MaterialKind::Dielectric => {
            let (outward_n, nint, cosine) = if r_in.dir.dot(rec.normal) > 0.0 {
                (-rec.normal, mat.ri, mat.ri * r_in.dir.dot(rec.normal))
            } else {
                (rec.normal, 1.0 / mat.ri, -r_in.dir.dot(rec.normal))
            };
            let refl = r_in.dir - 2.0 * r_in.dir.dot(rec.normal) * rec.normal;
            let refr = refract(r_in.dir, outward_n, nint);
            let refl_prob = match refr {
                Some(_) => schlick(cosine, mat.ri),
                None => 1.0,
            };
            let dir = if rng.f32_01() < refl_prob {
                refl.normalize()
            } else {
                refr.map_or_else(|| refl.normalize(), |r| r.normalize())
            };
            Some((Vec3::ONE, Ray { orig: rec.pos, dir }))
        }
    }
}

#[inline(always)]
fn trace(
    scene: &Scene,
    soa: &SpheresSoA,
    r: &Ray,
    depth: u32,
    max_depth: u32,
    rays: &mut u64,
    rng: &mut Rng,
) -> Vec3 {
    *rays += 1;
    let Some(rec) = hit_spheres(soa, r, MIN_T, MAX_T) else {
        return sky(r.dir);
    };
    let mat = &scene.materials[rec.id];
    if depth < max_depth
        && let Some((attenuation, scattered)) = scatter(mat, r, &rec, rng)
    {
        return mat.emissive
            + attenuation * trace(scene, soa, &scattered, depth + 1, max_depth, rays, rng);
    }
    mat.emissive
}

pub fn render(cfg: &RenderConfig, camera: &crate::scene::Camera) -> RenderOutput {
    let soa = SpheresSoA::new(cfg.scene);
    let width = cfg.width as usize;
    let inv_w = 1.0 / cfg.width as f32;
    let inv_h = 1.0 / cfg.height as f32;

    let mut pixels = vec![[0.0f32; 3]; (cfg.width * cfg.height) as usize];
    let rays: u64 = pixels
        .par_chunks_mut(width)
        .enumerate()
        .map(|(y, row)| {
            let mut row_rays: u64 = 0;
            for (x, px) in row.iter_mut().enumerate() {
                let mut rng = Rng::new(pixel_seed(x as u32, y as u32));
                let mut col = Vec3::ZERO;
                for _ in 0..cfg.spp {
                    let u = (x as f32 + rng.f32_01()) * inv_w;
                    let v = (y as f32 + rng.f32_01()) * inv_h;
                    let r = camera.ray(u, v, &mut rng);
                    col += trace(
                        cfg.scene,
                        &soa,
                        &r,
                        0,
                        cfg.max_depth,
                        &mut row_rays,
                        &mut rng,
                    );
                }
                col /= cfg.spp as f32;
                *px = col.to_array();
            }
            row_rays
        })
        .sum();
    RenderOutput { pixels, rays }
}
