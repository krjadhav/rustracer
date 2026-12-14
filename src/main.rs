use clap::{Parser, ValueEnum};
use rustracer::backends::{self, RenderConfig, RenderOutput};
use rustracer::scene::{Camera, Scene};
#[cfg(feature = "spectral")]
use rustracer::spectral;
use std::process::ExitCode;
use std::time::Instant;

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Scalar,
    Simd,
    Gpu,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
enum SceneKind {
    #[default]
    Reference,
    Helmet,
    #[cfg(feature = "spectral")]
    Prism,
}

impl SceneKind {
    fn build(self) -> Scene {
        match self {
            SceneKind::Reference => Scene::reference(),
            SceneKind::Helmet => Scene::helmet(),
            #[cfg(feature = "spectral")]
            SceneKind::Prism => Scene::prism(),
        }
    }
}

#[derive(Parser)]
#[command(
    name = "rustracer",
    about = "Path tracer with scalar, SIMD and GPU backends"
)]
struct Args {
    /// Rendering backend.
    #[arg(long, value_enum, default_value = "scalar")]
    backend: Backend,

    /// Scene to render.
    #[arg(long, value_enum, default_value = "reference")]
    scene: SceneKind,

    /// Image width in pixels.
    #[arg(long, default_value_t = 1280)]
    width: u32,

    /// Image height in pixels.
    #[arg(long, default_value_t = 720)]
    height: u32,

    /// Samples per pixel.
    #[arg(long, default_value_t = 4)]
    spp: u32,

    /// Maximum path bounces.
    #[arg(long, default_value_t = 10)]
    max_depth: u32,

    /// Output PNG path.
    #[arg(long, default_value = "out.png")]
    output: String,

    /// Print only the Mrays/s number (for scripting).
    #[arg(long)]
    quiet: bool,

    /// Spectral rendering: one wavelength per ray, CIE 1931 reconstruction.
    /// Requires the `spectral` cargo feature; scalar backend only.
    #[cfg(feature = "spectral")]
    #[arg(long)]
    spectral: bool,
}

fn dispatch(args: &Args, cfg: &RenderConfig, camera: &Camera) -> Result<RenderOutput, String> {
    #[cfg(feature = "spectral")]
    if args.spectral {
        if args.backend != Backend::Scalar {
            return Err("--spectral is currently scalar-only".into());
        }
        return Ok(spectral::render(cfg, camera));
    }
    match args.backend {
        Backend::Scalar => Ok(backends::scalar::render(cfg, camera)),
        Backend::Simd => Ok(backends::simd::render(cfg, camera)),
        Backend::Gpu => backends::gpu::render(cfg, camera),
    }
}

fn save_png(
    pixels: &[[f32; 3]],
    width: u32,
    height: u32,
    exposure: f32,
    path: &str,
) -> image::ImageResult<()> {
    let mut img = image::RgbImage::new(width, height);
    for (i, p) in pixels.iter().enumerate() {
        let x = (i as u32) % width;
        // v = 0 is the bottom of the image; PNG rows start at the top.
        let y = height - 1 - (i as u32) / width;
        let gamma = 1.0 / 2.2;
        let to_u8 = |c: f32| -> u8 {
            let c = (c * exposure).max(0.0).powf(gamma);
            (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        };
        img.put_pixel(x, y, image::Rgb([to_u8(p[0]), to_u8(p[1]), to_u8(p[2])]));
    }
    img.save(path)
}

fn main() -> ExitCode {
    let args = Args::parse();
    let scene = args.scene.build();
    let aspect = args.width as f32 / args.height as f32;
    let camera = match args.scene {
        SceneKind::Helmet => Camera::helmet(aspect),
        _ => Camera::reference(aspect),
    };
    let cfg = RenderConfig {
        scene: &scene,
        width: args.width,
        height: args.height,
        spp: args.spp,
        max_depth: args.max_depth,
    };

    let start = Instant::now();
    let result: Result<RenderOutput, String> = dispatch(&args, &cfg, &camera);
    let elapsed = start.elapsed();

    let out = match result {
        Ok(out) => out,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // The helmet is lit by the sky alone. Compensate for the dim environment.
    let exposure = if matches!(args.scene, SceneKind::Helmet) {
        3.0
    } else {
        1.0
    };
    if let Err(e) = save_png(&out.pixels, args.width, args.height, exposure, &args.output) {
        eprintln!("error writing {}: {e}", args.output);
        return ExitCode::FAILURE;
    }

    let mrays = out.rays as f64 / elapsed.as_secs_f64() / 1.0e6;
    if args.quiet {
        println!("{mrays:.2}");
    } else {
        println!(
            "{}x{} @ {} spp, {} rays in {:.2}s -> {:.2} Mrays/s ({})",
            args.width,
            args.height,
            args.spp,
            out.rays,
            elapsed.as_secs_f64(),
            mrays,
            args.output
        );
    }
    ExitCode::SUCCESS
}
