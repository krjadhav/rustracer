//! Procedural hard-surface model. Y is up, the visor faces +Z.
use crate::mesh::{Mesh, Triangle};
use crate::scene::{Camera, Material, MaterialKind, Scene};
use glam::{Quat, Vec3, vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const SHELL: usize = 0;
const VISOR: usize = 1;
const SEAL: usize = 2;
const TRIM: usize = 3;

struct Model(Vec<Triangle>);

impl Model {
    // Tessellate a parametric patch, sharing positions and normals across quads.
    fn patch(
        &mut self,
        material: usize,
        cols: usize,
        rows: usize,
        surface: impl Fn(f32, f32) -> (Vec3, Vec3),
    ) {
        let row = |j| {
            (0..=cols)
                .map(|i| surface(i as f32 / cols as f32, j as f32 / rows as f32))
                .collect::<Vec<_>>()
        };
        let mut prev = row(0);
        for j in 1..=rows {
            let next = row(j);
            for i in 0..cols {
                let (a, b, c, d) = (prev[i], prev[i + 1], next[i + 1], next[i]);
                for [(a, na), (b, nb), (c, nc)] in [[a, b, c], [a, c, d]] {
                    let (ab, ac) = (b - a, c - a);
                    if ab.cross(ac).length_squared() > 1e-16 {
                        self.0.push(Triangle {
                            a,
                            ab,
                            ac,
                            normals: [na, nb, nc],
                            material,
                        });
                    }
                }
            }
            prev = next;
        }
    }

    // Project the six faces of a box onto the surface of a smaller box
    // expanded by a sphere. Concentrate subdivisions on the rounded edges.
    fn plate(&mut self, mat: usize, center: Vec3, half: Vec3, r: f32, rot: Quat) {
        let inner = half - r;
        for axis in 0..3 {
            for sign in [-1., 1.] {
                self.patch(mat, 9, 9, |u, v| {
                    let mut p = Vec3::ZERO;
                    p[axis] = half[axis] * sign;
                    for (i, t) in [((axis + 1) % 3, u), ((axis + 2) % 3, v)] {
                        let x = t * 9.;
                        p[i] = if x <= 4. {
                            -half[i] + r * x / 4.
                        } else {
                            inner[i] + r * (x - 5.) / 4.
                        };
                    }
                    let base = p.clamp(-inner, inner);
                    let normal = (p - base).normalize();
                    (center + rot * (base + r * normal), rot * normal)
                });
            }
        }
    }

    // Turn a radial profile around the local Z axis.
    fn dial(&mut self, center: Vec3, rot: Quat, radius: f32) {
        let profile = [
            (0., 0.24),
            (0.34, 0.24),
            (0.39, 0.2),
            (0.43, 0.12),
            (0.5, 0.12),
            (0.53, 0.24),
            (0.85, 0.24),
            (0.96, 0.18),
            (1., 0.08),
            (1., -0.35),
            (0., -0.35),
        ];
        for (i, w) in profile.windows(2).enumerate() {
            let ((r, z), (s, h)) = (w[0], w[1]);
            let mat = match i {
                2..=4 => SEAL,
                0 | 1 | 8 => TRIM,
                _ => SHELL,
            };
            self.patch(mat, 40, 1, |u, v| {
                let (y, x) = (u * TAU).sin_cos();
                let radial = vec3(x, y, 0.);
                let pos = radial * (r + v * (s - r)) + Vec3::Z * (z + v * (h - z));
                let n = (radial * (z - h) + Vec3::Z * (s - r)).normalize();
                (center + rot * (radius * pos), rot * n)
            });
        }
    }

    fn shell(&mut self) {
        let radii = vec3(0.97, 1.09, 1.04);
        self.patch(SEAL, 96, 56, |u, v| {
            let p = direction(u * TAU, (v - 0.5) * PI);
            (p * radii, (p / radii).normalize())
        });
        // Split each half of the visor at the vertical panel line.
        for side in [-1., 1.] {
            for (start, end) in [(0., 0.235), (0.235, 1.05), (1.05, PI)] {
                for band in 0..3 {
                    let visor = band == 1 && start < 1.;
                    self.patch(if visor { VISOR } else { SHELL }, 32, 24, |u, v| {
                        let angle = start + (end - start) * u;
                        let brow = 0.285 + 0.32 * (angle - 0.235).clamp(0., 0.815);
                        let jaw = -0.425 + 0.56 * (angle - 0.55).clamp(0., 0.5);
                        let levels = [-FRAC_PI_2, jaw, brow, FRAC_PI_2];
                        let lat = levels[band] + (levels[band + 1] - levels[band]) * v;
                        let p = direction(side * angle, lat);
                        let n = (p / radii).normalize();
                        let seam = if band != 1 {
                            1.
                        } else if start == 0. {
                            1. - u
                        } else if start > 1. {
                            u
                        } else {
                            u.min(1. - u)
                        };
                        let bevel = (seam.min(v).min(1. - v) * 24.).min(1.);
                        let lift = if visor { 0.029 } else { 0.052 };
                        (radii * p + n * (lift * bevel), n)
                    });
                }
            }
        }
    }

    fn fittings(&mut self, side: f32) {
        let yaw = Quat::from_rotation_y(side * 0.42);
        let ear = Quat::from_rotation_y(side * FRAC_PI_2);
        self.plate(
            TRIM,
            vec3(side * 0.924, -0.035, -0.145),
            vec3(0.144, 0.46, 0.39),
            0.125,
            Quat::IDENTITY,
        );
        self.dial(vec3(side * 1.065, -0.08, -0.16), ear, 0.425);
        self.dial(
            vec3(side * 0.802, 0.47, 0.568),
            Quat::from_rotation_y(side * 0.94),
            0.105,
        );
        self.plate(
            TRIM,
            vec3(side * 0.88, 0.12, 0.38),
            vec3(0.115, 0.43, 0.21),
            0.075,
            Quat::from_rotation_x(0.21),
        );
        self.plate(
            SHELL,
            vec3(side * 0.625, -0.515, 0.645),
            vec3(0.225, 0.31, 0.155),
            0.085,
            yaw * Quat::from_rotation_z(-side * 0.64),
        );
        self.plate(
            TRIM,
            vec3(side * 0.54, -0.696, 0.643),
            vec3(0.30, 0.115, 0.16),
            0.088,
            yaw * Quat::from_rotation_z(side * 0.34),
        );
        // Twin curved rails running below the visor and into the cheek sockets.
        for (y, r) in [(0., 0.048), (-0.094, 0.027)] {
            self.patch(TRIM, 36, 14, |u, v| {
                let a = 0.29 + u * 0.76;
                let lat = -0.50 + y + 0.29 * (u * u);
                let n = direction(side * a, lat);
                let tangent = vec3(side * a.cos(), 0., -a.sin());
                let up = n.cross(tangent);
                let normal = n * (TAU * v).cos() + up * (TAU * v).sin();
                (n * vec3(1.06, 1.18, 1.13) + r * normal, normal)
            });
        }
        self.plate(
            SHELL,
            vec3(side * 0.837, 0.13, 0.599),
            vec3(0.053, 0.398, 0.076),
            0.039,
            Quat::from_rotation_x(-0.13) * Quat::from_rotation_z(side * 0.11),
        );
        self.dial(vec3(side * 0.335, -0.64, 0.955), yaw, 0.18);
    }
}

fn direction(angle: f32, lat: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    let (y, r) = lat.sin_cos();
    vec3(r * s, y, r * c)
}

impl Scene {
    pub fn helmet() -> Self {
        let mut model = Model(Vec::new());
        model.shell();
        for side in [-1., 1.] {
            model.fittings(side);
        }
        let pitch = Quat::from_rotation_x(0.22);
        model.plate(
            SHELL,
            vec3(0., -0.705, 0.875),
            vec3(0.30, 0.305, 0.255),
            0.175,
            pitch,
        );
        model.plate(
            TRIM,
            vec3(0., -0.835, 1.024),
            vec3(0.205, 0.235, 0.165),
            0.088,
            pitch,
        );
        model.plate(
            SHELL,
            vec3(0., -0.90, 1.065),
            vec3(0.16, 0.18, 0.15),
            0.06,
            pitch,
        );
        for i in 0..4 {
            let offset = vec3(0., -0.06 + i as f32 * 0.042, 0.149);
            model.plate(
                SEAL,
                vec3(0., -0.90, 1.065) + pitch * offset,
                vec3(0.101, 0.009, 0.006),
                0.005,
                pitch,
            );
        }
        let materials = [
            vec3(0.90, 0.91, 0.94),
            vec3(0.62, 0.70, 0.8),
            vec3(0.22, 0.28, 0.36),
            vec3(0.56, 0.63, 0.72),
        ]
        .map(|albedo| Material {
            kind: MaterialKind::Lambert,
            albedo,
            emissive: Vec3::ZERO,
            roughness: 0.,
            ri: 0.,
        })
        .to_vec();
        Scene {
            spheres: Vec::new(),
            materials,
            mesh: Some(Mesh::new(model.0)),
        }
    }
}

impl Camera {
    pub fn helmet(aspect: f32) -> Self {
        let from = vec3(-2.45, 1.55, 8.);
        let fov = 2.0 * (0.186 / aspect.min(1.)).atan().to_degrees();
        Self::new(
            from,
            vec3(0., -0.11, 0.),
            Vec3::Y,
            fov,
            aspect,
            0.,
            from.length(),
        )
    }
}
