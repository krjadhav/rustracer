//! Spectral rendering variant: one wavelength per ray in [380, 780] nm,
//! CIE 1931 reconstruction to sRGB at the end. Dielectrics disperse via a
//! Cauchy equation, which is what produces the rainbow fringes.

use crate::backends::{RenderConfig, RenderOutput, pixel_seed};
use crate::scene::{
    Hit, MAX_T, MIN_T, Material, MaterialKind, Ray, Rng, Scene, hit_spheres, refract, schlick, sky,
};
use glam::Vec3;

pub const LAMBDA_MIN: f32 = 380.0;
pub const LAMBDA_MAX: f32 = 780.0;

/// Cauchy dispersion: n(lambda) = ri + B / lambda^2, lambda in nm.
/// B is exaggerated relative to real flint glass (~10x) so the fringes
/// survive Monte Carlo noise at blog-friendly sample counts.
const CAUCHY_B: f32 = 12000.0;

#[inline(always)]
fn ri_at(mat: &Material, lambda_nm: f32) -> f32 {
    mat.ri + CAUCHY_B / (lambda_nm * lambda_nm)
}

/// Map an RGB color to a scalar reflectance/radiance at a wavelength:
/// piecewise-linear through blue (380nm), green (580nm), red (780nm).
/// White stays 1.0 everywhere; pure hues confine energy to their band.
#[inline(always)]
fn rgb_at(color: Vec3, lambda_nm: f32) -> f32 {
    let t = ((lambda_nm - LAMBDA_MIN) / (LAMBDA_MAX - LAMBDA_MIN)).clamp(0.0, 1.0);
    if t < 0.5 {
        color.z + (color.y - color.z) * (t * 2.0)
    } else {
        color.y + (color.x - color.y) * (t * 2.0 - 1.0)
    }
}

/// Wyman-Sloan-Shirley piecewise-Gaussian fit of the CIE 1931 matching
/// functions (JCGT 2013). lambda in nm.
#[inline(always)]
fn gauss(x: f32, mu: f32, sigma1: f32, sigma2: f32) -> f32 {
    let sigma = if x < mu { sigma1 } else { sigma2 };
    let t = (x - mu) / sigma;
    (-0.5 * t * t).exp()
}

#[inline(always)]
pub fn cie_xyz(lambda: f32) -> Vec3 {
    let x = 1.056 * gauss(lambda, 599.8, 37.9, 31.0) + 0.362 * gauss(lambda, 442.0, 16.0, 26.7)
        - 0.065 * gauss(lambda, 501.1, 20.4, 26.2);
    let y = 0.821 * gauss(lambda, 568.8, 46.9, 40.5) + 0.286 * gauss(lambda, 530.9, 16.3, 31.1);
    let z = 1.217 * gauss(lambda, 437.0, 11.8, 36.0) + 0.681 * gauss(lambda, 459.0, 26.0, 13.8);
    Vec3::new(x, y, z)
}

#[inline(always)]
fn xyz_to_linear_srgb(xyz: Vec3) -> Vec3 {
    let r = 3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z;
    let g = -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z;
    let b = 0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z;
    Vec3::new(r, g, b)
}

/// Normalization so that a constant unit radiance (equal-energy white)
/// maps to Y = 1: the reciprocal of the integral of the y-bar function.
fn white_normalization() -> f32 {
    let mut sum = 0.0;
    let mut lambda = LAMBDA_MIN;
    while lambda <= LAMBDA_MAX {
        sum += cie_xyz(lambda).y;
        lambda += 1.0;
    }
    1.0 / sum
}

#[inline(always)]
fn scatter(
    mat: &Material,
    lambda: f32,
    r_in: &Ray,
    rec: &Hit,
    rng: &mut Rng,
) -> Option<(f32, Ray)> {
    match mat.kind {
        MaterialKind::Lambert => {
            let target = rec.pos + rec.normal + rng.unit_vector();
            let scattered = Ray {
                orig: rec.pos,
                dir: (target - rec.pos).normalize(),
            };
            Some((rgb_at(mat.albedo, lambda), scattered))
        }
        MaterialKind::Metal => {
            let refl = r_in.dir - 2.0 * r_in.dir.dot(rec.normal) * rec.normal;
            let dir = (refl + mat.roughness * rng.in_unit_sphere()).normalize();
            if dir.dot(rec.normal) > 0.0 {
                Some((rgb_at(mat.albedo, lambda), Ray { orig: rec.pos, dir }))
            } else {
                None
            }
        }
        MaterialKind::Dielectric => {
            let ri = ri_at(mat, lambda);
            let (outward_n, nint, cosine) = if r_in.dir.dot(rec.normal) > 0.0 {
                (-rec.normal, ri, ri * r_in.dir.dot(rec.normal))
            } else {
                (rec.normal, 1.0 / ri, -r_in.dir.dot(rec.normal))
            };
            let refl = r_in.dir - 2.0 * r_in.dir.dot(rec.normal) * rec.normal;
            let refr = refract(r_in.dir, outward_n, nint);
            let refl_prob = match refr {
                Some(_) => schlick(cosine, ri),
                None => 1.0,
            };
            let dir = if rng.f32_01() < refl_prob {
                refl.normalize()
            } else {
                refr.map_or_else(|| refl.normalize(), |r| r.normalize())
            };
            Some((1.0, Ray { orig: rec.pos, dir }))
        }
    }
}

#[inline(always)]
fn trace(
    scene: &Scene,
    r: &Ray,
    lambda: f32,
    depth: u32,
    max_depth: u32,
    rays: &mut u64,
    rng: &mut Rng,
) -> f32 {
    *rays += 1;
    let Some(rec) = hit_spheres(r, &scene.spheres, MIN_T, MAX_T) else {
        return rgb_at(sky(r.dir), lambda);
    };
    let mat = &scene.materials[rec.id];
    let emissive = rgb_at(mat.emissive, lambda);
    if depth < max_depth
        && let Some((attenuation, scattered)) = scatter(mat, lambda, r, &rec, rng)
    {
        return emissive
            + attenuation * trace(scene, &scattered, lambda, depth + 1, max_depth, rays, rng);
    }
    emissive
}

pub fn render(cfg: &RenderConfig, camera: &crate::scene::Camera) -> RenderOutput {
    let mut pixels = vec![[0.0f32; 3]; (cfg.width * cfg.height) as usize];
    let mut rays: u64 = 0;
    let inv_w = 1.0 / cfg.width as f32;
    let inv_h = 1.0 / cfg.height as f32;
    let span = LAMBDA_MAX - LAMBDA_MIN;
    let scale = span * white_normalization();

    for y in 0..cfg.height {
        for x in 0..cfg.width {
            let mut rng = Rng::new(pixel_seed(x, y));
            let mut xyz = Vec3::ZERO;
            for s in 0..cfg.spp {
                // Stratified wavelength: each pixel samples the full
                // spectrum evenly, which removes most color noise.
                let lambda = LAMBDA_MIN + span * (s as f32 + rng.f32_01()) / cfg.spp as f32;
                let u = (x as f32 + rng.f32_01()) * inv_w;
                let v = (y as f32 + rng.f32_01()) * inv_h;
                let r = camera.ray(u, v, &mut rng);
                let l = trace(cfg.scene, &r, lambda, 0, cfg.max_depth, &mut rays, &mut rng);
                // Monte Carlo estimate of the CIE integral: pdf = 1/span,
                // normalized so equal-energy white lands at Y = 1.
                xyz += l * cie_xyz(lambda) * scale;
            }
            xyz /= cfg.spp as f32;
            let rgb = xyz_to_linear_srgb(xyz).max(Vec3::ZERO);
            pixels[(y * cfg.width + x) as usize] = rgb.to_array();
        }
    }
    RenderOutput { pixels, rays }
}
