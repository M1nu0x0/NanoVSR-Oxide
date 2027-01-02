use burn::prelude::*;

use crate::{
    block::{ConvBlock, ConvBlockConfig, RGB},
    propagation::{conv_blocks, frames, next_hidden},
    reconstruction::{Reconstruction, ReconstructionConfig},
};

/// Unidirectional NanoVSR (ONEWAY in the paper), in its fused inference form.
///
/// Every frame only sees the frames before it, so a live stream can be upscaled without waiting
/// for later frames. The quality is slightly lower than with [`NanoVsr`](crate::NanoVsr).
///
/// Should be created with [`NanoVsrOnewayConfig`].
///
/// ```no_run
/// use burn::prelude::*;
/// use nanovsr_oxide::NanoVsrOnewayConfig;
///
/// # fn run(device: Device, video: Vec<Tensor<4>>) -> Result<(), Box<dyn std::error::Error>> {
/// let model = NanoVsrOnewayConfig::nano_226k()
///     .init(&device)
///     .load_safetensors("nanovsr_226k_oneway_deploy.safetensors")?;
///
/// let mut state = None;
/// for frame in video {
///     let (upscaled, next) = model.step(frame, state);
///     state = Some(next);
///     // Show or save `upscaled`.
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Module, Debug)]
pub struct NanoVsrOneway {
    feat_extract: ConvBlock,
    forward_net: Vec<ConvBlock>,
    reconstruction: Reconstruction,
}

/// Configuration to create a [`NanoVsrOneway`] model.
#[derive(Config, Debug)]
pub struct NanoVsrOnewayConfig {
    /// The number of feature channels (F in the paper).
    pub num_features: usize,
    /// The number of propagation blocks (N in the paper).
    pub num_blocks: usize,
}

impl NanoVsrOnewayConfig {
    /// NanoVSR-226k-ONEWAY, the only size with official weights.
    #[must_use]
    pub fn nano_226k() -> Self {
        Self::new(32, 8)
    }

    /// Initialize a new [`NanoVsrOneway`] model.
    #[must_use]
    pub fn init(&self, device: &Device) -> NanoVsrOneway {
        let features = self.num_features;

        NanoVsrOneway {
            feat_extract: ConvBlockConfig::new(RGB, features).init(device),
            forward_net: conv_blocks(self.num_blocks, features, device),
            reconstruction: ReconstructionConfig::new(features, features).init(device),
        }
    }
}

impl NanoVsrOneway {
    /// Upscale the next RGB frame of a stream, in `[0, 1]`.
    ///
    /// Returns the upscaled frame and the state to pass in with the following frame. Pass `None`
    /// for the first frame, and after a scene cut. The output is not clamped and can slightly
    /// leave `[0, 1]`.
    ///
    /// # Shapes
    /// - Frame: `[batch, 3, height, width]`
    /// - State: `[batch, features, height, width]`
    /// - Output: `[batch, 3, 4 * height, 4 * width]`
    #[must_use]
    pub fn step(&self, frame: Tensor<4>, state: Option<Tensor<4>>) -> (Tensor<4>, Tensor<4>) {
        let features = self.feat_extract.forward(frame.clone());
        let state = next_hidden(&self.forward_net, features, state);
        let output = self.reconstruction.forward(state.clone(), frame);

        (output, state)
    }

    /// Upscale a clip of RGB frames in `[0, 1]`.
    ///
    /// Gives the same result as calling [`step`](Self::step) on every frame.
    ///
    /// # Shapes
    /// - Clip: `[batch, frames, 3, height, width]`
    /// - Output: `[batch, frames, 3, 4 * height, 4 * width]`
    #[must_use]
    pub fn forward(&self, clip: Tensor<5>) -> Tensor<5> {
        let mut state = None;
        let outputs = frames(&clip)
            .map(|frame| {
                let (output, next) = self.step(frame, state.take());
                state = Some(next);
                output
            })
            .collect();

        Tensor::stack(outputs, 1)
    }
}
