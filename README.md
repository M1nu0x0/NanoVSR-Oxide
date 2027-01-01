# nanovsr-oxide

Unofficial Rust implementation of [NanoVSR](https://github.com/filippawlicki/nanovsr)
(ECCV 2026), a small recurrent network for 4× video super-resolution.

> Not affiliated with or endorsed by the NanoVSR authors.

It works as a [Python package](#python) and as a [Rust crate](#rust). Neither needs PyTorch.

## Python

The package is not on PyPI yet, so install it from GitHub. This builds it from source, which needs
Python 3.10 or newer, Rust 1.95 or newer, and some minutes.

```console
pip install "nanovsr-oxide[video] @ git+https://github.com/M1nu0x0/NanoVSR-Oxide"
```

Upscale a video file, including its audio:

```python
from nanovsr_oxide import NanoVSR

model = NanoVSR("644k")
model.predict("input.mp4")  # saves input_x4.mp4
```

The official models are `226k`, `644k`, `1.7m`, `5.4m` and `226k-oneway`. They are downloaded on
first use. You can also pass the path of a `*_deploy.safetensors` file.

To use your own frames, pass RGB arrays of shape `[height, width, 3]`, either `uint8` or `float32`
in `[0, 1]`:

```python
for upscaled in model.stream(frames):  # any number of frames
    ...

upscaled = model.upscale(clip)  # a short clip at once, [frames, height, width, 3]
```

`226k-oneway` only looks at past frames. Its `stream` returns every frame before it reads the next
one, so it suits live video. The other models also look at future frames. They work in clips of 15
frames, with 5 extra frames on both sides so that the quality doesn't drop where two clips meet.

The model runs on the GPU through Vulkan, or Metal on a Mac, and on the CPU if there is none.
Choose with `NanoVSR("644k", device="cpu")`. For CUDA, which is faster on NVIDIA GPUs, build the
package with that feature:

```console
pip install "nanovsr-oxide[video] @ git+https://github.com/M1nu0x0/NanoVSR-Oxide" --config-settings=build-args="--features cuda"
```

## Rust

### Installation

The crate is not on crates.io yet, so add it from GitHub, together with Burn. It needs Rust 1.95 or
newer.

```console
cargo add --git https://github.com/M1nu0x0/NanoVSR-Oxide nanovsr-oxide --features vulkan
cargo add burn@0.22.1 --no-default-features
```

Pick the feature for the hardware you want to run on:

| Feature | Hardware | Device |
| - | - | - |
| `vulkan` | NVIDIA, AMD and Intel GPUs | `Device::vulkan(Default::default())` |
| `cuda` | NVIDIA GPUs, faster than `vulkan` | `Device::cuda(0)` |
| `metal` | Apple GPUs | `Device::metal(Default::default())` |
| `wgpu` | GPUs through WebGPU | `Device::wgpu(Default::default())` |
| `flex` | CPU | `Device::flex()` |

`metal` and `wgpu` have not been tested yet.

`cuda` only needs the NVIDIA driver, not the CUDA Toolkit. For now it also needs an older `llvm-sys`,
because the latest one breaks the build:

```console
cargo update -p llvm-sys --precise 231.0.5
```

### Weights

The weights are not part of this repository. The NanoVSR authors publish them on
[Hugging Face](https://huggingface.co/filippawlicki/nanovsr) under the MIT License, in the
[safetensors](https://github.com/huggingface/safetensors) format. Download the file for the model
size you want:

| Model | Config | File |
| - | - | - |
| 226k | `NanoVsrConfig::nano_226k()` | `nanovsr_226k_deploy.safetensors` |
| 644k | `NanoVsrConfig::nano_644k()` | `nanovsr_644k_deploy.safetensors` |
| 1.7M | `NanoVsrConfig::nano_1_7m()` | `nanovsr_1.7m_deploy.safetensors` |
| 5.4M | `NanoVsrConfig::nano_5_4m()` | `nanovsr_5.4m_deploy.safetensors` |
| 226k-ONEWAY | `NanoVsrOnewayConfig::nano_226k()` | `nanovsr_226k_oneway_deploy.safetensors` |

226k-ONEWAY is for [live video](#live-video). The other models give better quality.

For example, to get the 226k model:

```console
curl -L --create-dirs -o weights/nanovsr_226k_deploy.safetensors https://huggingface.co/filippawlicki/nanovsr/resolve/main/nanovsr_226k_deploy.safetensors
```

Then load it into the matching config:

```rust
let model = NanoVsrConfig::nano_226k()
    .init(&device)
    .load_safetensors("weights/nanovsr_226k_deploy.safetensors")?;
```

Only the `_deploy` files work. The `.pth` checkpoints hold the larger network used for training.

### Usage

The model takes a clip as a tensor and returns it with 4× the height and width. Reading and writing
video files is up to you.

```rust
use burn::prelude::*;
use nanovsr_oxide::NanoVsrConfig;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::vulkan(Default::default());

    let model = NanoVsrConfig::nano_226k()
        .init(&device)
        .load_safetensors("weights/nanovsr_226k_deploy.safetensors")?;

    // [batch, frames, channels, height, width], RGB in [0, 1].
    let clip = Tensor::<5>::zeros([1, 15, 3, 180, 320], &device);
    let upscaled = model.forward(clip).clamp(0.0, 1.0);

    println!("{:?}", upscaled.dims()); // [1, 15, 3, 720, 1280]
    Ok(())
}
```

Every frame uses the whole clip, so memory use grows with its length. Split long videos into short
clips, such as 15 frames. The frames next to a split change slightly. If that is visible, run each
clip with about 5 extra frames on both sides and drop them from the output.

#### Live video

The model above needs the whole clip before it can upscale the first frame. For live video, use the
unidirectional model instead. It takes one frame at a time and only looks at the frames before it:

```rust
let model = NanoVsrOnewayConfig::nano_226k()
    .init(&device)
    .load_safetensors("weights/nanovsr_226k_oneway_deploy.safetensors")?;

let mut state = None;
for frame in video { // [batch, channels, height, width]
    let (upscaled, next) = model.step(frame, state);
    state = Some(next);
}
```

Set `state` back to `None` after a scene cut.

#### Half precision

On a GPU, `f16` is faster and looks the same. Configure the device before you create the model:

```rust
use burn::tensor::FloatDType;

let mut device = Device::vulkan(Default::default());
device.configure(FloatDType::F16)?;
```

A device can only be configured once. To run models of both types on one device, leave it as it is,
load the weights with `load_safetensors_as(path, FloatDType::F16)` and create the input with the
same type.

## Speed

Milliseconds per frame for the 226k model, from 180×320 to 720×1280 in clips of 15 frames, on an
RTX 5060:

| | `f32` | `f16` |
| - | - | - |
| `cuda` | 14.5 | 10.0 |
| `vulkan` | 45.1 | 29.9 |
| PyTorch (CUDA) | 7.7 | 4.9 |

To measure it on your own GPU, clone this repository, download the weights and run:

```console
cargo run --release --features vulkan --example benchmark -- weights/nanovsr_226k_deploy.safetensors vulkan f16
```

## License

[MIT](LICENSE). This project is based on NanoVSR, © 2026 Filip Pawlicki, Marcel Kańduła,
Marcin Pucek, Kamil Dobies, also under the MIT License.
See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## Citation

If you use this in research, please cite the original paper:

```bibtex
@InProceedings{pawlicki2026nanovsr,
      author    = {Pawlicki, Filip and Ka{\'n}du{\l}a, Marcel and Pucek, Marcin and Dobies, Kamil},
      title     = {NanoVSR: Towards Real-Time Video Super-Resolution on Edge Devices},
      booktitle = {Computer Vision -- ECCV 2026},
      year      = {2026},
      publisher = {Springer Nature Switzerland},
      address   = {Cham},
      pages     = {620--639},
      isbn      = {978-3-032-37356-4},
      doi       = {10.1007/978-3-032-37356-4_34},
      url       = {https://doi.org/10.1007/978-3-032-37356-4_34},
}
```
