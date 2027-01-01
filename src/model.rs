use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        interpolate::{Interpolate2d, Interpolate2dConfig, InterpolateMode},
    },
    prelude::*,
};

use crate::block::{ConvBlock, ConvBlockConfig, UpsampleBlock, UpsampleBlockConfig, conv3x3};

/// The upscaling factor. It is fixed by the architecture and the released weights.
pub const SCALE: usize = 4;

/// The number of color channels of the input and the output.
const RGB: usize = 3;

/// The width of the last, full-resolution stage. It is the same for every model size.
const HIGH_RES_FEATURES: usize = 32;

/// Bidirectional NanoVSR, in its fused inference form.
///
/// Should be created with [`NanoVsrConfig`].
#[derive(Module, Debug)]
pub struct NanoVsr {
    feat_extract: ConvBlock,
    forward_net: Vec<ConvBlock>,
    backward_net: Vec<ConvBlock>,
    fusion: Conv2d,
    upsample1: UpsampleBlock,
    upsample2: UpsampleBlock,
    conv_last: Conv2d,
    upscale_input: Interpolate2d,
}

/// Configuration to create a [`NanoVsr`] model.
#[derive(Config, Debug)]
pub struct NanoVsrConfig {
    /// The number of feature channels (F in the paper).
    pub num_features: usize,
    /// The number of blocks in each propagation direction (N in the paper).
    pub num_blocks: usize,
}

impl NanoVsrConfig {
    /// NanoVSR-226k.
    #[must_use]
    pub fn nano_226k() -> Self {
        Self::new(32, 8)
    }

    /// NanoVSR-644k, the baseline of the paper.
    #[must_use]
    pub fn nano_644k() -> Self {
        Self::new(48, 12)
    }

    /// NanoVSR-1.7M.
    #[must_use]
    pub fn nano_1_7m() -> Self {
        Self::new(64, 20)
    }

    /// NanoVSR-5.4M.
    #[must_use]
    pub fn nano_5_4m() -> Self {
        Self::new(96, 30)
    }

    /// Initialize a new [`NanoVsr`] model.
    #[must_use]
    pub fn init(&self, device: &Device) -> NanoVsr {
        let features = self.num_features;
        let propagation = || {
            (0..self.num_blocks)
                .map(|_| ConvBlockConfig::new(features, features).init(device))
                .collect()
        };

        NanoVsr {
            feat_extract: ConvBlockConfig::new(RGB, features).init(device),
            forward_net: propagation(),
            backward_net: propagation(),
            fusion: Conv2dConfig::new([2 * features, features], [1, 1]).init(device),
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

impl NanoVsr {
    /// Upscale a clip of RGB frames in `[0, 1]`.
    ///
    /// Every frame sees the whole clip, so memory use grows with the number of frames. The output
    /// is not clamped and can slightly leave `[0, 1]`.
    ///
    /// # Shapes
    /// - Clip: `[batch, frames, 3, height, width]`
    /// - Output: `[batch, frames, 3, 4 * height, 4 * width]`
    #[must_use]
    pub fn forward(&self, clip: Tensor<5>) -> Tensor<5> {
        let features = self.extract_features(clip.clone());

        // The backward pass starts at the last frame, so its states are reversed to match the
        // frames. The forward pass is lazy and only advances as each frame is reconstructed.
        let backward: Vec<_> = propagate(&self.backward_net, frames(&features).rev()).collect();
        let forward = propagate(&self.forward_net, frames(&features));

        let outputs = frames(&clip)
            .zip(forward)
            .zip(backward.into_iter().rev())
            .map(|((frame, forward), backward)| self.reconstruct(frame, forward, backward))
            .collect();

        Tensor::stack(outputs, 1)
    }

    /// Run the feature extraction on all frames as one batch.
    fn extract_features(&self, clip: Tensor<5>) -> Tensor<5> {
        let [batch, num_frames, _, height, width] = clip.dims();
        let features = self.feat_extract.forward(clip.flatten(0, 1));
        let num_features = features.dims()[1];

        features.reshape([batch, num_frames, num_features, height, width])
    }

    /// Fuse both directions, upsample them and add the result to the bilinear upscaled frame.
    fn reconstruct(&self, frame: Tensor<4>, forward: Tensor<4>, backward: Tensor<4>) -> Tensor<4> {
        let x = self.fusion.forward(Tensor::cat(vec![forward, backward], 1));
        let x = self.upsample1.forward(x);
        let x = self.upsample2.forward(x);
        let x = self.conv_last.forward(x);

        x + self.upscale_input.forward(frame)
    }
}

/// Run the blocks over the frames in order, adding the previous hidden state to each input.
///
/// Returns the hidden state of every frame, computed lazily.
fn propagate(
    blocks: &[ConvBlock],
    frames: impl Iterator<Item = Tensor<4>>,
) -> impl Iterator<Item = Tensor<4>> {
    let mut previous: Option<Tensor<4>> = None;

    frames.map(move |features| {
        let input = match previous.take() {
            Some(previous) => features + previous,
            None => features,
        };
        let hidden = blocks.iter().fold(input, |x, block| block.forward(x));
        previous = Some(hidden.clone());

        hidden
    })
}

/// Iterate over the frames of a `[batch, frames, channels, height, width]` tensor.
fn frames(clip: &Tensor<5>) -> impl DoubleEndedIterator<Item = Tensor<4>> {
    clip.clone().iter_dim(1).map(|frame| frame.squeeze_dim(1))
}
