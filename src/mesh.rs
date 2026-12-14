//! A depth-first BVH. Each node stores the index just past its subtree,
//! so both the CPU and WGSL can skip a missed box without a stack.
use crate::scene::{Hit, MAX_T, MIN_T, Ray};
use glam::Vec3;

#[derive(Clone, Copy)]
pub(crate) struct Triangle {
    pub a: Vec3,
    pub ab: Vec3,
    pub ac: Vec3,
    pub normals: [Vec3; 3],
    pub material: usize,
}

impl Triangle {
    fn center(&self) -> Vec3 {
        self.a + (self.ab + self.ac) / 3.0
    }

    // Möller–Trumbore, with barycentric interpolation for smooth shading.
    fn hit(&self, r: &Ray, closest: &mut f32) -> Option<Hit> {
        let p = r.dir.cross(self.ac);
        let det = self.ab.dot(p);
        if det.abs() < 1e-10 {
            return None;
        }
        let tvec = r.orig - self.a;
        let inv = det.recip();
        let u = tvec.dot(p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = tvec.cross(self.ab);
        let v = r.dir.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = self.ac.dot(q) * inv;
        if t < MIN_T || t >= *closest {
            return None;
        }
        *closest = t;
        let [a, b, c] = self.normals;
        let n = (a * (1.0 - u - v) + b * u + c * v).normalize();
        Some(Hit {
            pos: r.at(t),
            normal: if n.dot(r.dir) > 0.0 { -n } else { n },
            id: self.material,
        })
    }
}

pub(crate) struct Node {
    pub min: Vec3,
    pub max: Vec3,
    pub skip: usize,
    pub first: usize,
    pub count: usize,
}

impl Node {
    fn intersects(&self, r: &Ray, inv: Vec3, closest: f32) -> bool {
        let mut lo = MIN_T;
        let mut hi = closest;
        for i in 0..3 {
            if r.dir[i] == 0.0 {
                if r.orig[i] < self.min[i] || r.orig[i] > self.max[i] {
                    return false;
                }
                continue;
            }
            let a = (self.min[i] - r.orig[i]) * inv[i];
            let b = (self.max[i] - r.orig[i]) * inv[i];
            lo = lo.max(a.min(b));
            hi = hi.min(a.max(b));
        }
        lo <= hi
    }
}

pub struct Mesh {
    pub(crate) nodes: Vec<Node>,
    pub(crate) triangles: Vec<Triangle>,
}

impl Mesh {
    pub(crate) fn new(mut triangles: Vec<Triangle>) -> Self {
        let mut nodes = Vec::new();
        Self::build(&mut nodes, &mut triangles, 0);
        Self { nodes, triangles }
    }

    fn build(nodes: &mut Vec<Node>, tris: &mut [Triangle], first: usize) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = -min;
        for t in tris.iter() {
            for p in [t.a, t.a + t.ab, t.a + t.ac] {
                min = min.min(p);
                max = max.max(p);
            }
        }
        let index = nodes.len();
        let leaf = tris.len() <= 6;
        // Pad flat boxes slightly to allow for roundoff at grazing angles.
        nodes.push(Node {
            min: min - 1e-5,
            max: max + 1e-5,
            first,
            count: if leaf { tris.len() } else { 0 },
            skip: 0,
        });
        if !leaf {
            let axis = (max - min).max_position();
            let mid = tris.len() / 2;
            tris.select_nth_unstable_by(mid, |a, b| a.center()[axis].total_cmp(&b.center()[axis]));
            let (left, right) = tris.split_at_mut(mid);
            Self::build(nodes, left, first);
            Self::build(nodes, right, first + mid);
        }
        nodes[index].skip = nodes.len();
    }

    pub fn hit(&self, r: &Ray) -> Option<Hit> {
        let inv = r.dir.recip();
        let mut closest = MAX_T;
        let mut result = None;
        let mut i = 0;
        while i < self.nodes.len() {
            let node = &self.nodes[i];
            if !node.intersects(r, inv, closest) {
                i = node.skip;
                continue;
            }
            for tri in &self.triangles[node.first..node.first + node.count] {
                if let Some(hit) = tri.hit(r, &mut closest) {
                    result = Some(hit);
                }
            }
            i += 1;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;

    #[test]
    fn parallel_ray_on_box_boundary_is_inside() {
        let node = Node {
            min: Vec3::ZERO,
            max: Vec3::ONE,
            skip: 1,
            first: 0,
            count: 0,
        };
        let ray = Ray {
            orig: Vec3::new(0., 0.5, 2.),
            dir: -Vec3::Z,
        };
        assert!(node.intersects(&ray, ray.dir.recip(), MAX_T));
        assert!(!node.intersects(&ray, ray.dir.recip(), 0.5));
        let outside = Ray {
            orig: ray.orig - Vec3::X,
            ..ray
        };
        assert!(!node.intersects(&outside, outside.dir.recip(), MAX_T));
    }

    #[test]
    fn helmet_bvh_matches_linear_search() {
        let scene = Scene::helmet();
        let mesh = scene.mesh.as_ref().unwrap();
        assert_eq!(mesh.nodes[0].skip, mesh.nodes.len());
        for y in -2..=2 {
            for x in -2..=2 {
                let ray = Ray {
                    orig: Vec3::new(x as f32 * 0.7, y as f32 * 0.7, 4.),
                    dir: -Vec3::Z,
                };
                let mut best = MAX_T;
                let mut expected = None;
                for tri in &mesh.triangles {
                    if let Some(hit) = tri.hit(&ray, &mut best) {
                        expected = Some(hit);
                    }
                }
                let actual = scene.hit(&ray);
                assert_eq!(actual.as_ref().map(|h| h.pos), expected.map(|h| h.pos));
                if let Some(hit) = actual {
                    assert!(hit.normal.is_normalized());
                    assert!(hit.id < scene.materials.len());
                } else {
                    assert!(x != 0 || y != 0);
                }
            }
        }
    }
}
