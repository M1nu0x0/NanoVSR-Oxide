use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        interpolate::{Interpolate2d, Interpolate2dConfig, InterpolateMode},
    },
    prelude::*,
};

use crate::block::{RGB, UpsampleBlock, UpsampleBlockConfig, conv3x3};

/// The upscaling factor. It is fixed by the architecture and the released weights.
pub const SCALE: usize = 4;

/// The width of the last, full-resolution stage. It is the same for every model size.
const HIGH_RES_FEATURES: usize = 32;

/// Turns the hidden state of a frame into the upscaled frame.
///
/// The network only predicts what bilinear upscaling misses, so its output is added to the
/// bilinear upscaled frame.
#[derive(Module, Debug)]
pub(crate) struct Reconstruction {
    fusion: Conv2d,
    upsample1: UpsampleBlock,
    upsample2: UpsampleBlock,
    conv_last: Conv2d,
    upscale_input: Interpolate2d,
}

/// Configuration to create a [`Reconstruction`].
#[derive(Config, Debug)]
pub(crate) struct ReconstructionConfig {
    /// The number of channels in the hidden state, over all propagation directions.
    pub num_hidden: usize,
    /// The number of feature channels.
    pub num_features: usize,
}

impl ReconstructionConfig {
    /// Initialize a new [`Reconstruction`].
    pub(crate) fn init(&self, device: &Device) -> Reconstruction {
        let features = self.num_features;

        Reconstruction {
            fusion: Conv2dConfig::new([self.num_hidden, features], [1, 1]).init(device),
            upsample1: UpsampleBlockConfig::new(features, features).init(device),
            upsample2: UpsampleBlockConfig::new(features, HIGH_RES_FEATURES).init(device),
            conv_last: conv3x3(HIGH_RES_FEATURES, RGB, device),
            upscale_input: Interpolate2dConfig::new()
                .with_scale_factor(Some([SCALE as f32; 2]))
                .with_mode(InterpolateMode::Linear)
                .with_align_corners(false)
                .init(),
        }
    }
}

impl Reconstruction {
    /// # Shapes
    /// - Hidden: `[batch, hidden, height, width]`
    /// - Frame: `[batch, 3, height, width]`
    /// - Output: `[batch, 3, 4 * height, 4 * width]`
    pub(crate) fn forward(&self, hidden: Tensor<4>, frame: Tensor<4>) -> Tensor<4> {
        let x = self.fusion.forward(hidden);
        let x = self.upsample1.forward(x);
        let x = self.upsample2.forward(x);
        let x = self.conv_last.forward(x);

        x + self.upscale_input.forward(frame)
    }
}
