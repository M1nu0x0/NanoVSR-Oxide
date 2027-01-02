use burn::{
    nn::{
        LeakyRelu, LeakyReluConfig, PRelu, PReluConfig, PaddingConfig2d, PixelShuffle,
        PixelShuffleConfig,
        conv::{Conv2d, Conv2dConfig},
    },
    prelude::*,
};

/// The number of color channels of the input and the output.
pub(crate) const RGB: usize = 3;

/// A 3×3 convolution that keeps the spatial size.
pub(crate) fn conv3x3(channels_in: usize, channels_out: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([channels_in, channels_out], [3, 3])
        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
        .init(device)
}

/// The fused RepVGG block: a 3×3 convolution followed by a leaky ReLU.
///
/// NanoVSR trains this block with parallel 3×3, 1×1 and identity branches, which collapse into
/// this single convolution for inference.
#[derive(Module, Debug)]
pub(crate) struct ConvBlock {
    conv: Conv2d,
    activation: LeakyRelu,
}

/// Configuration to create a [`ConvBlock`].
#[derive(Config, Debug)]
pub(crate) struct ConvBlockConfig {
    /// The number of input channels.
    pub channels_in: usize,
    /// The number of output channels.
    pub channels_out: usize,
}

impl ConvBlockConfig {
    /// Initialize a new [`ConvBlock`].
    pub(crate) fn init(&self, device: &Device) -> ConvBlock {
        ConvBlock {
            conv: conv3x3(self.channels_in, self.channels_out, device),
            activation: LeakyReluConfig::new().with_negative_slope(0.1).init(),
        }
    }
}

impl ConvBlock {
    /// # Shapes
    /// - Input: `[batch, channels_in, height, width]`
    /// - Output: `[batch, channels_out, height, width]`
    pub(crate) fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        self.activation.forward(self.conv.forward(input))
    }
}

/// Doubles the spatial size with a 3×3 convolution, a pixel shuffle and a PReLU.
#[derive(Module, Debug)]
pub(crate) struct UpsampleBlock {
    conv: Conv2d,
    shuffle: PixelShuffle,
    activation: PRelu,
}

/// Configuration to create an [`UpsampleBlock`].
#[derive(Config, Debug)]
pub(crate) struct UpsampleBlockConfig {
    /// The number of input channels.
    pub channels_in: usize,
    /// The number of output channels, after the pixel shuffle.
    pub channels_out: usize,
}

impl UpsampleBlockConfig {
    const FACTOR: usize = 2;

    /// Initialize a new [`UpsampleBlock`].
    pub(crate) fn init(&self, device: &Device) -> UpsampleBlock {
        let channels_shuffled = self.channels_out * Self::FACTOR * Self::FACTOR;

        UpsampleBlock {
            conv: conv3x3(self.channels_in, channels_shuffled, device),
            shuffle: PixelShuffleConfig::new(Self::FACTOR).init(),
            activation: PReluConfig::new().init(device),
        }
    }
}

impl UpsampleBlock {
    /// # Shapes
    /// - Input: `[batch, channels_in, height, width]`
    /// - Output: `[batch, channels_out, 2 * height, 2 * width]`
    pub(crate) fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.conv.forward(input);
        let x = self.shuffle.forward(x);
        self.activation.forward(x)
    }
}
