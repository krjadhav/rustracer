# rustracer

A Rust path tracer with three interchangeable backends — scalar, portable SIMD,
and GPU compute — plus a spectral rendering mode that splits light into
wavelengths and produces real dispersion. One binary, one scene definition,
apples-to-apples Mrays/s on 2026 hardware.

Inspired by [aras-p's Daily Pathtracer
series](https://aras-p.info/blog/2018/03/28/Daily-Pathtracer-Part-0-Intro) and
its C++ SIMD numbers from 2018. This project re-runs that experiment on Apple
Silicon with today's Rust, then goes past it: `std::simd`, a headless wgpu
compute backend, and wavelength-per-ray spectral rendering with Cauchy
dispersion — the image below is something the original RGB-only tracer cannot
produce.

![Spectral dispersion through a dielectric sphere](assets/spectral_dispersion.png)

## Quick start

Requires nightly Rust (`std::simd` is still unstable; the toolchain is pinned
in `rust-toolchain.toml`).

```sh
cargo run --release -- --backend scalar --output out.png
cargo run --release -- --backend simd
cargo run --release -- --backend gpu
```

Useful flags: `--width`, `--height`, `--spp`, `--max-depth`, `--output`.
`cargo run --release -- --help` lists everything.

The spectral variant lives behind a cargo feature:

```sh
cargo run --release --features spectral -- \
    --backend scalar --scene prism --spectral --spp 256 \
    --output dispersion.png
```

## Backends

All three backends render the same 9-sphere scene (ground, lambertian, metal,
dielectric, one emissive sphere), share the same xorshift32 RNG with
deterministic per-pixel seeds, and print Mrays/s. Their outputs match to
within a handful of subpixels per frame.

- **scalar** — plain `f32`, one ray at a time, single-threaded. The readable
  baseline; every other backend is measured against it.
- **simd** — sphere data in structure-of-arrays layout, hit-tested 8 spheres
  at a time with `std::simd` (portable SIMD), rows scheduled across cores with
  rayon. Scatter logic stays scalar per ray.
- **gpu** — a wgpu compute shader in WGSL, headless, writes PNG directly. Runs
  on Metal, Vulkan, and DX12 with no code changes.

## Benchmarks

Measured on an Apple M3 Max, 1280x720 @ 64 spp, 10 max bounces, release build
with fat LTO. Reproduce with `scripts/bench.sh`.

| backend | Mrays/s |
|---------|---------|
| scalar  | 25.4    |
| simd    | 174.6   |
| gpu     | 1889.1  |

That is a 6.9× win for SIMD over scalar, and 74× for the GPU over scalar. For
context, the C++ SSE4.1 version of this same scene measured 45.5 Mrays/s on
2018 hardware; the simd backend here is 3.8× that, and even the
single-threaded scalar baseline lands within 2× of it.

GPU numbers include one-time pipeline setup (<2% at this sample count).

## Reference render

| scalar | simd | gpu |
|--------|------|-----|
| ![scalar](assets/reference.png) | ![simd](assets/simd.png) | ![gpu](assets/gpu.png) |

## How the spectral mode works

Each ray carries one wavelength sampled in [380, 780] nm, stratified per pixel
so every pixel sees the full spectrum evenly — that stratification removes
most of the chroma noise you'd otherwise get. Dielectrics refract with a
Cauchy equation `n(λ) = n0 + B/λ²`, so blue light bends more than red and the
glass sphere throws rainbow fringes. Radiance accumulates in CIE 1931 XYZ
(space via the Wyman–Sloan–Shirley analytic fits) and converts to sRGB at the
end.

## Layout

- `src/scene.rs` — scene, materials, camera, RNG shared by all backends
- `src/backends/` — `scalar.rs`, `simd.rs`, `gpu.rs`
- `src/shaders/pathtrace.wgsl` — the GPU path tracer
- `src/spectral.rs` — wavelength sampling, CIE, dispersion (feature-gated)
- `benches/render.rs` — criterion benches for the CPU backends
- `scripts/bench.sh` — the table above, regenerated

## Blog post

Write-up with the full analysis: (TBD)

## License

MIT
