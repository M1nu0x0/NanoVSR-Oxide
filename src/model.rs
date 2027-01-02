use burn::prelude::*;

use crate::{
    block::{ConvBlock, ConvBlockConfig, RGB},
    propagation::{conv_blocks, frames, propagate},
    reconstruction::{Reconstruction, ReconstructionConfig},
};

/// Bidirectional NanoVSR, in its fused inference form.
///
/// Should be created with [`NanoVsrConfig`].
#[derive(Module, Debug)]
pub struct NanoVsr {
    feat_extract: ConvBlock,
    forward_net: Vec<ConvBlock>,
    backward_net: Vec<ConvBlock>,
    reconstruction: Reconstruction,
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

        NanoVsr {
            feat_extract: ConvBlockConfig::new(RGB, features).init(device),
            forward_net: conv_blocks(self.num_blocks, features, device),
            backward_net: conv_blocks(self.num_blocks, features, device),
            reconstruction: ReconstructionConfig::new(2 * features, features).init(device),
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
            .map(|((frame, forward), backward)| {
                let hidden = Tensor::cat(vec![forward, backward], 1);
                self.reconstruction.forward(hidden, frame)
            })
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
}
