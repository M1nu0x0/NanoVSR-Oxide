//! Compares the outputs with the original PyTorch implementation.
//!
//! The reference data comes from `scripts/generate_reference.py`. The tests run on the CPU, and
//! also on the GPU when a GPU backend feature is enabled.

use std::fs;

use burn::{
    prelude::*,
    tensor::{DType, Tolerance},
};
use nanovsr_oxide::NanoVsrConfig;
use safetensors::SafeTensors;

const TINY_WEIGHTS: &str = "tests/fixtures/tiny_deploy.safetensors";
const OFFICIAL_WEIGHTS: &str = "weights/nanovsr_226k_deploy.safetensors";

#[test]
fn tiny_model_matches_pytorch() {
    assert_matches_pytorch(NanoVsrConfig::new(8, 2), TINY_WEIGHTS);
}

#[test]
#[ignore = "needs the official weights, see scripts/generate_reference.py"]
fn official_226k_matches_pytorch() {
    assert_matches_pytorch(NanoVsrConfig::nano_226k(), OFFICIAL_WEIGHTS);
}

#[test]
fn rejects_weights_of_another_model_size() {
    let wider = NanoVsrConfig::new(16, 2);
    let deeper = NanoVsrConfig::new(8, 3);
    let shallower = NanoVsrConfig::new(8, 1);

    for config in [wider, deeper, shallower] {
        let model = config.init(&Device::flex());
        assert!(model.load_safetensors(TINY_WEIGHTS).is_err(), "{config}");
    }
}

/// Run the model on the reference input and compare the outputs, on every enabled backend.
fn assert_matches_pytorch(config: NanoVsrConfig, weights: &str) {
    let [input, expected] = read_reference(weights);

    for (device, tolerance) in devices() {
        let model = config.init(&device).load_safetensors(weights).unwrap();
        let output = model.forward(Tensor::from_data(input.clone(), &device));

        output
            .into_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::absolute(tolerance));
    }
}

/// Read the input and the PyTorch output that are saved next to the weights.
fn read_reference(weights: &str) -> [TensorData; 2] {
    let path = weights.replace(".safetensors", "_reference.safetensors");
    let bytes = fs::read(&path).unwrap_or_else(|error| panic!("{path}: {error}"));
    let file = SafeTensors::deserialize(&bytes).unwrap();

    ["input", "output"].map(|name| {
        let tensor = file.tensor(name).unwrap();
        TensorData::from_bytes_vec(tensor.data().to_vec(), tensor.shape().to_vec(), DType::F32)
    })
}

/// The devices to test, with the largest absolute difference to accept.
fn devices() -> Vec<(Device, f32)> {
    vec![
        (Device::flex(), 1e-5),
        // CUDA multiplies f32 matrices as TF32, which keeps only 10 bits of mantissa. PyTorch does
        // the same by default, and is equally far from its own CPU output.
        #[cfg(feature = "cuda")]
        (Device::cuda(0), 5e-3),
        #[cfg(feature = "vulkan")]
        (Device::vulkan(Default::default()), 1e-5),
        #[cfg(feature = "metal")]
        (Device::metal(Default::default()), 1e-4),
        #[cfg(feature = "wgpu")]
        (Device::wgpu(Default::default()), 1e-4),
    ]
}
