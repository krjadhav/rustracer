use criterion::{Criterion, criterion_group, criterion_main};
use rustracer::backends::{RenderConfig, scalar, simd};
use rustracer::scene::{Camera, Scene};

fn bench_backends(c: &mut Criterion) {
    let scene = Scene::reference();
    let camera = Camera::reference(16.0 / 9.0);
    let cfg = RenderConfig {
        scene: &scene,
        width: 320,
        height: 180,
        spp: 4,
        max_depth: 10,
    };

    c.bench_function("scalar 320x180 @4spp", |b| {
        b.iter(|| scalar::render(&cfg, &camera))
    });
    c.bench_function("simd 320x180 @4spp", |b| {
        b.iter(|| simd::render(&cfg, &camera))
    });
}

criterion_group!(benches, bench_backends);
criterion_main!(benches);
