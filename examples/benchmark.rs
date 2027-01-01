//! Measures the inference speed of NanoVSR-226k.
//!
//! ```console
//! cargo run --release --features vulkan --example benchmark -- \
//!     weights/nanovsr_226k_deploy.safetensors vulkan f16
//! ```
//!
//! See the README for where to download the weights.
//!
//! Uses the same setting as the paper: clips of 15 frames, 180×320 to 720×1280.

use std::{
    env,
    error::Error,
    time::{Duration, Instant},
};

use burn::{
    prelude::*,
    tensor::{Distribution, ExecutionError, FloatDType},
};
use nanovsr_oxide::NanoVsrConfig;

const FRAMES: usize = 15;
const CLIP: [usize; 5] = [1, FRAMES, 3, 180, 320];
const WARMUP: usize = 5;
const RUNS: usize = 20;

fn main() -> Result<(), Box<dyn Error>> {
    // Read the arguments.
    let args: Vec<String> = env::args().skip(1).collect();
    let [weights, backend, dtype] = args.as_slice() else {
        return Err("usage: benchmark <weights> <cuda|vulkan|metal|wgpu> <f32|f16>".into());
    };

    // Open the device. The float type applies to everything created on it afterwards.
    let mut device = open_device(backend)?;
    device.configure(match dtype.as_str() {
        "f32" => FloatDType::F32,
        "f16" => FloatDType::F16,
        other => return Err(format!("unknown dtype: {other}").into()),
    })?;

    // Load the model and make a random clip.
    let model = NanoVsrConfig::nano_226k()
        .init(&device)
        .load_safetensors(weights)?;
    let clip = Tensor::<5>::random(CLIP, Distribution::Uniform(0.0, 1.0), &device);

    // Time a single run, including the wait for the GPU to finish.
    let run = || -> Result<Duration, ExecutionError> {
        let start = Instant::now();
        let _ = model.forward(clip.clone());
        device.sync()?;
        Ok(start.elapsed())
    };

    // Warm up, because the first runs compile the kernels and pick the fastest ones.
    for _ in 0..WARMUP {
        run()?;
    }

    // Measure.
    let mut times = (0..RUNS).map(|_| run()).collect::<Result<Vec<_>, _>>()?;
    times.sort();

    // Report the time per frame.
    let [min, median, max] =
        [0, RUNS / 2, RUNS - 1].map(|i| times[i].as_secs_f64() * 1000.0 / FRAMES as f64);
    println!(
        "{backend} {dtype}: {median:.3} ms/frame ({:.0} FPS), min {min:.3}, max {max:.3}",
        1000.0 / median,
    );

    Ok(())
}

fn open_device(backend: &str) -> Result<Device, String> {
    match backend {
        #[cfg(feature = "cuda")]
        "cuda" => Ok(Device::cuda(0)),
        #[cfg(feature = "vulkan")]
        "vulkan" => Ok(Device::vulkan(Default::default())),
        #[cfg(feature = "metal")]
        "metal" => Ok(Device::metal(Default::default())),
        #[cfg(feature = "wgpu")]
        "wgpu" => Ok(Device::wgpu(Default::default())),
        other => Err(format!(
            "unknown backend, or its feature is disabled: {other}"
        )),
    }
}
