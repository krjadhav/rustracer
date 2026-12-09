use crate::scene::{Hit, Material, MaterialKind, Ray, Rng, Scene, refract, schlick, sky};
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

/// Integrate one RGB path using the backend's intersection routine.
#[inline(always)]
pub(super) fn trace(
    scene: &Scene,
    mut ray: Ray,
    max_depth: u32,
    rays: &mut u64,
    rng: &mut Rng,
    hit: impl Fn(&Ray) -> Option<Hit>,
) -> Vec3 {
    let mut radiance = Vec3::ZERO;
    let mut throughput = Vec3::ONE;
    for depth in 0..=max_depth {
        *rays += 1;
        let Some(rec) = hit(&ray) else {
            radiance += throughput * sky(ray.dir);
            break;
        };
        let mat = &scene.materials[rec.id];
        radiance += throughput * mat.emissive;
        if depth == max_depth {
            break;
        }
        let Some((attenuation, scattered)) = scatter(mat, &ray, &rec, rng) else {
            break;
        };
        throughput *= attenuation;
        if depth >= 2 {
            let survival = throughput.max_element().min(1.0);
            if rng.f32_01() >= survival {
                break;
            }
            throughput /= survival;
        }
        ray = scattered;
    }
    radiance
}
