//! Scalar backend: plain `f32`, one ray at a time, single-threaded.
//! This is the pedagogical baseline every other backend is measured against.

use crate::backends::{RenderConfig, RenderOutput, pixel_seed};
use crate::scene::{
    Hit, MAX_T, MIN_T, Material, MaterialKind, Ray, Rng, Scene, hit_spheres, refract, schlick, sky,
};
use glam::Vec3;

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
            let refl_prob = match refract(r_in.dir, outward_n, nint) {
                Some(_) => schlick(cosine, mat.ri),
                None => 1.0,
            };
            let dir = if rng.f32_01() < refl_prob {
                refl.normalize()
            } else {
                // refract() succeeded whenever refl_prob < 1.0
                match refract(r_in.dir, outward_n, nint) {
                    Some(refr) => refr.normalize(),
                    None => refl.normalize(),
                }
            };
            Some((Vec3::ONE, Ray { orig: rec.pos, dir }))
        }
    }
}

#[inline(always)]
fn trace(
    scene: &Scene,
    r: &Ray,
    depth: u32,
    max_depth: u32,
    rays: &mut u64,
    rng: &mut Rng,
) -> Vec3 {
    *rays += 1;
    let Some(rec) = hit_spheres(r, &scene.spheres, MIN_T, MAX_T) else {
        return sky(r.dir);
    };
    let mat = &scene.materials[rec.id];
    if depth < max_depth {
        if let Some((attenuation, scattered)) = scatter(mat, r, &rec, rng) {
            return mat.emissive
                + attenuation * trace(scene, &scattered, depth + 1, max_depth, rays, rng);
        }
    }
    mat.emissive
}

pub fn render(cfg: &RenderConfig, camera: &crate::scene::Camera) -> RenderOutput {
    let mut pixels = vec![[0.0f32; 3]; (cfg.width * cfg.height) as usize];
    let mut rays: u64 = 0;
    let inv_w = 1.0 / cfg.width as f32;
    let inv_h = 1.0 / cfg.height as f32;

    for y in 0..cfg.height {
        for x in 0..cfg.width {
            let mut rng = Rng::new(pixel_seed(x, y));
            let mut col = Vec3::ZERO;
            for _ in 0..cfg.spp {
                let u = (x as f32 + rng.f32_01()) * inv_w;
                let v = (y as f32 + rng.f32_01()) * inv_h;
                let r = camera.ray(u, v, &mut rng);
                col += trace(cfg.scene, &r, 0, cfg.max_depth, &mut rays, &mut rng);
            }
            col /= cfg.spp as f32;
            pixels[(y * cfg.width + x) as usize] = col.to_array();
        }
    }
    RenderOutput { pixels, rays }
}
