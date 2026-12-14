//! Sphere and mesh scenes, materials, camera and RNG.
//! Shared by all backends so renders are comparable.

use glam::Vec3;

pub const MIN_T: f32 = 0.001;
pub const MAX_T: f32 = 1.0e7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialKind {
    Lambert,
    Metal,
    Dielectric,
}

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub kind: MaterialKind,
    pub albedo: Vec3,
    pub emissive: Vec3,
    pub roughness: f32,
    pub ri: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}

pub struct Scene {
    /// Mesh scenes use triangle material indices instead of sphere indices.
    pub mesh: Option<crate::mesh::Mesh>,
    pub spheres: Vec<Sphere>,
    pub materials: Vec<Material>,
}

impl Scene {
    pub fn hit(&self, ray: &Ray) -> Option<Hit> {
        match &self.mesh {
            Some(mesh) => mesh.hit(ray),
            None => hit_spheres(ray, &self.spheres, MIN_T, MAX_T),
        }
    }

    /// The 9-sphere reference scene: ground sphere plus a mix of
    /// lambertian, metal, dielectric and one emissive sphere.
    pub fn reference() -> Self {
        let spheres = vec![
            Sphere {
                center: Vec3::new(0.0, -100.5, -1.0),
                radius: 100.0,
            },
            Sphere {
                center: Vec3::new(2.0, 0.0, -1.0),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(0.0, 0.0, -1.0),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(-2.0, 0.0, -1.0),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(2.0, 0.0, 1.0),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(0.0, 0.0, 1.0),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(-2.0, 0.0, 1.0),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(0.5, 1.0, 0.5),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(-1.5, 1.5, 0.0),
                radius: 0.3,
            },
        ];
        let materials = vec![
            Material {
                kind: MaterialKind::Lambert,
                albedo: Vec3::new(0.8, 0.8, 0.8),
                emissive: Vec3::ZERO,
                roughness: 0.0,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Lambert,
                albedo: Vec3::new(0.8, 0.4, 0.4),
                emissive: Vec3::ZERO,
                roughness: 0.0,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Lambert,
                albedo: Vec3::new(0.4, 0.8, 0.4),
                emissive: Vec3::ZERO,
                roughness: 0.0,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Metal,
                albedo: Vec3::new(0.4, 0.4, 0.8),
                emissive: Vec3::ZERO,
                roughness: 0.0,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Metal,
                albedo: Vec3::new(0.4, 0.8, 0.4),
                emissive: Vec3::ZERO,
                roughness: 0.0,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Metal,
                albedo: Vec3::new(0.4, 0.8, 0.4),
                emissive: Vec3::ZERO,
                roughness: 0.2,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Metal,
                albedo: Vec3::new(0.4, 0.8, 0.4),
                emissive: Vec3::ZERO,
                roughness: 0.6,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Dielectric,
                albedo: Vec3::new(0.4, 0.4, 0.4),
                emissive: Vec3::ZERO,
                roughness: 0.0,
                ri: 1.5,
            },
            Material {
                kind: MaterialKind::Lambert,
                albedo: Vec3::new(0.8, 0.6, 0.2),
                emissive: Vec3::new(30.0, 25.0, 15.0),
                roughness: 0.0,
                ri: 0.0,
            },
        ];
        Scene {
            spheres,
            materials,
            mesh: None,
        }
    }

    /// Prism scene for the spectral variant: a dielectric sphere with
    /// wavelength-dependent refraction index over a neutral ground.
    #[cfg(feature = "spectral")]
    pub fn prism() -> Self {
        let spheres = vec![
            Sphere {
                center: Vec3::new(0.0, -100.5, -1.0),
                radius: 100.0,
            },
            Sphere {
                center: Vec3::new(-2.2, 0.0, -1.0),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(2.2, 0.0, -1.0),
                radius: 0.5,
            },
            Sphere {
                center: Vec3::new(0.0, 0.0, -0.5),
                radius: 0.8,
            },
            Sphere {
                center: Vec3::new(-1.8, 2.2, 0.8),
                radius: 0.4,
            },
        ];
        let materials = vec![
            Material {
                kind: MaterialKind::Lambert,
                albedo: Vec3::splat(0.4),
                emissive: Vec3::ZERO,
                roughness: 0.0,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Metal,
                albedo: Vec3::new(0.9, 0.9, 0.9),
                emissive: Vec3::ZERO,
                roughness: 0.05,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Metal,
                albedo: Vec3::new(0.9, 0.9, 0.9),
                emissive: Vec3::ZERO,
                roughness: 0.05,
                ri: 0.0,
            },
            Material {
                kind: MaterialKind::Dielectric,
                albedo: Vec3::ONE,
                emissive: Vec3::ZERO,
                roughness: 0.0,
                ri: 1.5,
            },
            Material {
                kind: MaterialKind::Lambert,
                albedo: Vec3::new(0.8, 0.6, 0.2),
                emissive: Vec3::new(35.0, 29.0, 18.0),
                roughness: 0.0,
                ri: 0.0,
            },
        ];
        Scene {
            spheres,
            materials,
            mesh: None,
        }
    }
}

/// xorshift32, matching the reference generator so renders are reproducible.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u32,
}

impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng { state: seed | 1 }
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 15;
        self.state = x;
        x
    }

    #[inline(always)]
    pub fn f32_01(&mut self) -> f32 {
        (self.next_u32() & 0xFF_FFFF) as f32 / 16_777_216.0
    }

    #[inline(always)]
    pub fn in_unit_disk(&mut self) -> Vec3 {
        loop {
            let p = Vec3::new(2.0 * self.f32_01() - 1.0, 2.0 * self.f32_01() - 1.0, 0.0);
            if p.length_squared() < 1.0 {
                return p;
            }
        }
    }

    #[inline(always)]
    pub fn in_unit_sphere(&mut self) -> Vec3 {
        loop {
            let p = Vec3::new(
                2.0 * self.f32_01() - 1.0,
                2.0 * self.f32_01() - 1.0,
                2.0 * self.f32_01() - 1.0,
            );
            if p.length_squared() < 1.0 {
                return p;
            }
        }
    }

    #[inline(always)]
    pub fn unit_vector(&mut self) -> Vec3 {
        let z = self.f32_01() * 2.0 - 1.0;
        let a = self.f32_01() * 2.0 * std::f32::consts::PI;
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * a.cos(), r * a.sin(), z)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub orig: Vec3,
    pub dir: Vec3,
}

impl Ray {
    #[inline(always)]
    pub fn at(&self, t: f32) -> Vec3 {
        self.orig + self.dir * t
    }
}

pub struct Camera {
    origin: Vec3,
    lower_left: Vec3,
    horizontal: Vec3,
    vertical: Vec3,
    u: Vec3,
    v: Vec3,
    lens_radius: f32,
}

impl Camera {
    pub fn new(
        look_from: Vec3,
        look_at: Vec3,
        vup: Vec3,
        vfov_deg: f32,
        aspect: f32,
        aperture: f32,
        focus_dist: f32,
    ) -> Self {
        let lens_radius = aperture / 2.0;
        let theta = vfov_deg * std::f32::consts::PI / 180.0;
        let half_height = (theta / 2.0).tan();
        let half_width = aspect * half_height;
        let w = (look_from - look_at).normalize();
        let u = vup.cross(w).normalize();
        let v = w.cross(u);
        Camera {
            origin: look_from,
            lower_left: look_from
                - half_width * focus_dist * u
                - half_height * focus_dist * v
                - focus_dist * w,
            horizontal: 2.0 * half_width * focus_dist * u,
            vertical: 2.0 * half_height * focus_dist * v,
            u,
            v,
            lens_radius,
        }
    }

    /// Default camera for the reference scene.
    pub fn reference(aspect: f32) -> Self {
        Camera::new(
            Vec3::new(0.0, 2.0, 3.0),
            Vec3::ZERO,
            Vec3::Y,
            60.0,
            aspect,
            0.1,
            3.0,
        )
    }

    /// Camera basis and frustum data packed for GPU upload: six vec4s
    /// (origin+lens_radius, lower_left, horizontal, vertical, u, v).
    pub fn pack(&self) -> [[f32; 4]; 6] {
        let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        [
            v4(self.origin, self.lens_radius),
            v4(self.lower_left, 0.0),
            v4(self.horizontal, 0.0),
            v4(self.vertical, 0.0),
            v4(self.u, 0.0),
            v4(self.v, 0.0),
        ]
    }

    #[inline(always)]
    pub fn ray(&self, s: f32, t: f32, rng: &mut Rng) -> Ray {
        let rd = self.lens_radius * rng.in_unit_disk();
        let offset = self.u * rd.x + self.v * rd.y;
        let dir = self.lower_left + s * self.horizontal + t * self.vertical - self.origin - offset;
        Ray {
            orig: self.origin + offset,
            dir: dir.normalize(),
        }
    }
}

pub struct Hit {
    pub pos: Vec3,
    pub normal: Vec3,
    pub id: usize,
}

#[inline(always)]
pub fn hit_spheres(r: &Ray, spheres: &[Sphere], t_min: f32, t_max: f32) -> Option<Hit> {
    let mut best_t = t_max;
    let mut best: Option<Hit> = None;
    for (id, s) in spheres.iter().enumerate() {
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
        best_t = root;
        let pos = r.at(root);
        best = Some(Hit {
            pos,
            normal: (pos - s.center) / s.radius,
            id,
        });
    }
    best
}

#[inline(always)]
pub fn schlick(cosine: f32, ri: f32) -> f32 {
    let r0 = ((1.0 - ri) / (1.0 + ri)).powi(2);
    r0 + (1.0 - r0) * (1.0 - cosine).powi(5)
}

#[inline(always)]
pub fn refract(v: Vec3, n: Vec3, ni_over_nt: f32) -> Option<Vec3> {
    let uv = v.normalize();
    let dt = uv.dot(n);
    let discriminant = 1.0 - ni_over_nt * ni_over_nt * (1.0 - dt * dt);
    if discriminant > 0.0 {
        Some(ni_over_nt * (uv - n * dt) - n * discriminant.sqrt())
    } else {
        None
    }
}

#[inline(always)]
pub fn sky(dir: Vec3) -> Vec3 {
    let t = 0.5 * (dir.y + 1.0);
    ((1.0 - t) * Vec3::ONE + t * Vec3::new(0.5, 0.7, 1.0)) * 0.3
}
