//! Shared render driver types used by every backend.

pub mod gpu;
mod path;
pub mod scalar;
pub mod simd;

use crate::scene::Scene;

/// Everything a backend needs to produce an image.
pub struct RenderConfig<'a> {
    pub scene: &'a Scene,
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    pub max_depth: u32,
}

/// A finished render: linear RGB pixels plus the number of rays traced.
pub struct RenderOutput {
    pub pixels: Vec<[f32; 3]>,
    pub rays: u64,
}

/// Deterministic per-pixel seed shared by all backends so their outputs
/// can be compared pixel-for-pixel.
#[inline(always)]
pub fn pixel_seed(x: u32, y: u32) -> u32 {
    (x.wrapping_add(y.wrapping_mul(9781))).wrapping_mul(747_796_405) | 1
}
