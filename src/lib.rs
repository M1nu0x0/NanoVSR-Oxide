//! Unofficial Rust implementation of [NanoVSR](https://github.com/filippawlicki/nanovsr)
//! (ECCV 2026), a small recurrent network for 4× video super-resolution, built on
//! [Burn](https://burn.dev).
//!
//! The network is the fused, inference-only form of NanoVSR. It loads the official
//! `*_deploy.safetensors` weights from
//! [Hugging Face](https://huggingface.co/filippawlicki/nanovsr).
//!
//! ```no_run
//! use burn::prelude::*;
//! use nanovsr_oxide::NanoVsrConfig;
//!
//! # fn run(device: Device) -> Result<(), Box<dyn std::error::Error>> {
//! let model = NanoVsrConfig::nano_226k()
//!     .init(&device)
//!     .load_safetensors("nanovsr_226k_deploy.safetensors")?;
//!
//! // [batch, frames, channels, height, width], RGB in [0, 1].
//! let clip = Tensor::<5>::zeros([1, 15, 3, 180, 320], &device);
//! let upscaled = model.forward(clip).clamp(0.0, 1.0); // [1, 15, 3, 720, 1280]
//! # Ok(())
//! # }
//! ```

mod block;
mod model;
mod oneway;
mod propagation;
mod reconstruction;
mod weights;

pub use model::{NanoVsr, NanoVsrConfig};
pub use oneway::{NanoVsrOneway, NanoVsrOnewayConfig};
pub use reconstruction::SCALE;
