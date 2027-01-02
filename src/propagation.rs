use burn::prelude::*;

use crate::block::{ConvBlock, ConvBlockConfig};

/// The blocks that propagate the features in one direction.
pub(crate) fn conv_blocks(num_blocks: usize, features: usize, device: &Device) -> Vec<ConvBlock> {
    (0..num_blocks)
        .map(|_| ConvBlockConfig::new(features, features).init(device))
        .collect()
}

/// Run the blocks over the frames in order.
///
/// Returns the hidden state of every frame, computed lazily.
pub(crate) fn propagate(
    blocks: &[ConvBlock],
    frames: impl Iterator<Item = Tensor<4>>,
) -> impl Iterator<Item = Tensor<4>> {
    let mut previous = None;

    frames.map(move |features| {
        let hidden = next_hidden(blocks, features, previous.take());
        previous = Some(hidden.clone());

        hidden
    })
}

/// Run the blocks on one frame, adding the hidden state of the previous one to its features.
pub(crate) fn next_hidden(
    blocks: &[ConvBlock],
    features: Tensor<4>,
    previous: Option<Tensor<4>>,
) -> Tensor<4> {
    let input = match previous {
        Some(previous) => features + previous,
        None => features,
    };

    blocks.iter().fold(input, |x, block| block.forward(x))
}

/// Iterate over the frames of a `[batch, frames, channels, height, width]` tensor.
pub(crate) fn frames(clip: &Tensor<5>) -> impl DoubleEndedIterator<Item = Tensor<4>> {
    clip.clone().iter_dim(1).map(|frame| frame.squeeze_dim(1))
}
