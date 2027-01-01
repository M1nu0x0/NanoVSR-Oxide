//! The native part of the `nanovsr_oxide` Python package.
//!
//! It only moves frames between NumPy and Burn. Everything else, such as finding the weights and
//! splitting a video into clips, is written in Python.

use std::{fmt::Display, path::PathBuf};

use burn::{
    prelude::*,
    tensor::{DType, DeviceType, ExecutionError, FloatDType, IntDType},
};
use nanovsr_oxide::{NanoVsr, NanoVsrConfig, NanoVsrOneway, NanoVsrOnewayConfig};
use numpy::{
    Element, IntoPyArray, PyArray4, PyArrayMethods, PyReadonlyArray4, PyUntypedArrayMethods,
    ndarray::Dimension,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

/// A loaded model on a device.
#[pyclass(frozen)]
struct Engine {
    network: Network,
    device: Device,
    dtype: FloatDType,
    /// The name of the device, such as `vulkan`.
    #[pyo3(get)]
    device_name: &'static str,
}

enum Network {
    Bidirectional(NanoVsr),
    Oneway(NanoVsrOneway),
}

/// What a unidirectional model remembers of the past frames. It stays on the device.
#[pyclass(frozen)]
struct State(Tensor<4>);

/// Frames as `[frames, height, width, 3]`, either as bytes or as floats in `[0, 1]`.
#[derive(FromPyObject)]
enum Frames<'py> {
    Bytes(PyReadonlyArray4<'py, u8>),
    Floats(PyReadonlyArray4<'py, f32>),
}

impl Frames<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Bytes(frames) => frames.shape(),
            Self::Floats(frames) => frames.shape(),
        }
    }
}

#[pymethods]
impl Engine {
    #[new]
    fn new(
        py: Python<'_>,
        weights: PathBuf,
        num_features: usize,
        num_blocks: usize,
        oneway: bool,
        device: &str,
        half: Option<bool>,
    ) -> PyResult<Self> {
        let (device, device_name) = open_device(device)?;
        let supports_half = device_name != "cpu" && device.supports_dtype(FloatDType::F16);
        let dtype = match half {
            Some(true) if !supports_half => {
                let message = format!("half precision is not supported on {device_name}");
                return Err(PyValueError::new_err(message));
            }
            Some(false) => FloatDType::F32,
            _ if supports_half => FloatDType::F16,
            _ => FloatDType::F32,
        };

        let network = py
            .detach(|| {
                if oneway {
                    NanoVsrOnewayConfig::new(num_features, num_blocks)
                        .init(&device)
                        .load_safetensors_as(weights, dtype)
                        .map(Network::Oneway)
                } else {
                    NanoVsrConfig::new(num_features, num_blocks)
                        .init(&device)
                        .load_safetensors_as(weights, dtype)
                        .map(Network::Bidirectional)
                }
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;

        Ok(Self {
            network,
            device,
            dtype,
            device_name,
        })
    }

    /// Whether the model runs in half precision.
    #[getter]
    fn half(&self) -> bool {
        self.dtype == FloatDType::F16
    }

    /// Upscale consecutive frames. Returns them in the type of the input, with the new state.
    ///
    /// Only unidirectional models have a state.
    #[pyo3(signature = (frames, state=None))]
    fn upscale<'py>(
        &self,
        py: Python<'py>,
        frames: Frames<'py>,
        state: Option<&State>,
    ) -> PyResult<(Bound<'py, PyAny>, Option<State>)> {
        let state = state.map(|state| state.0.clone());
        if let Some(state) = &state
            && state.dims()[2..] != frames.shape()[1..3]
        {
            let message = "all frames of a stream must have the same size";
            return Err(PyValueError::new_err(message));
        }

        let (output, state) = match frames {
            Frames::Bytes(frames) => {
                let data = read_frames(&frames, |byte| f32::from(byte) / 255.0)?;
                let (output, state) = py.detach(|| {
                    let (output, state) = self.run(data, state);
                    (self.read_bytes(output), state)
                });
                (to_numpy(py, output?)?.into_any(), state)
            }
            Frames::Floats(frames) => {
                let data = read_frames(&frames, |float| float)?;
                let (output, state) = py.detach(|| {
                    let (output, state) = self.run(data, state);
                    (read_floats(output), state)
                });
                (to_numpy(py, output?)?.into_any(), state)
            }
        };

        Ok((output, state.map(State)))
    }
}

impl Engine {
    /// Run the model on `[frames, height, width, 3]`. The output is clamped to `[0, 1]`.
    fn run(
        &self,
        (rows, shape): (TensorData, [usize; 4]),
        state: Option<Tensor<4>>,
    ) -> (Tensor<4>, Option<Tensor<4>>) {
        let rows = Tensor::<2>::from_data(rows, (&self.device, self.dtype.into()));
        let frames = rows.reshape(shape).permute([0, 3, 1, 2]);

        let (output, state) = match &self.network {
            Network::Bidirectional(model) => {
                let output = model.forward(frames.unsqueeze_dim(0));
                (output.squeeze_dim(0), None)
            }
            Network::Oneway(model) => {
                let mut state = state;
                let outputs = frames
                    .split(1, 0)
                    .into_iter()
                    .map(|frame| {
                        let (output, next) = model.step(frame, state.take());
                        state = Some(next);
                        output
                    })
                    .collect();
                (Tensor::cat(outputs, 0), state)
            }
        };

        (output.permute([0, 2, 3, 1]).clamp(0.0, 1.0), state)
    }

    /// Wait for the device and copy the values to memory, as bytes.
    fn read_bytes(&self, output: Tensor<4>) -> PyResult<(Vec<u8>, [usize; 4])> {
        let shape = output.dims();
        let output = into_rows((output * 255.0).round());
        // Converting on the device is a lot faster, and leaves less to copy.
        let data = if self.device.supports_dtype(DType::U8) {
            output.cast(IntDType::U8).try_into_data()
        } else {
            output.try_into_data()
        };

        into_vec(data, shape)
    }
}

/// Open a device by name. `auto` picks the fastest one that is available.
fn open_device(name: &str) -> PyResult<(Device, &'static str)> {
    match name {
        "auto" => {
            #[cfg(feature = "cuda")]
            if !Device::enumerate(DeviceType::Cuda).is_empty() {
                return open_device("cuda");
            }
            #[cfg(target_os = "macos")]
            let (gpu, gpu_name) = (DeviceType::Metal, "metal");
            #[cfg(not(target_os = "macos"))]
            let (gpu, gpu_name) = (DeviceType::Vulkan, "vulkan");

            if Device::enumerate(gpu).is_empty() {
                open_device("cpu")
            } else {
                open_device(gpu_name)
            }
        }
        "cpu" => Ok((Device::flex(), "cpu")),
        #[cfg(feature = "cuda")]
        "cuda" => Ok((Device::cuda(0), "cuda")),
        #[cfg(target_os = "macos")]
        "metal" => Ok((Device::metal(Default::default()), "metal")),
        #[cfg(not(target_os = "macos"))]
        "vulkan" => Ok((Device::vulkan(Default::default()), "vulkan")),
        other => Err(PyValueError::new_err(format!(
            "unknown device, or this build does not include it: {other}"
        ))),
    }
}

/// Copy a NumPy array of any memory layout. Returns it as rows, see [`into_rows`], with its shape.
fn read_frames<T: Element + Copy>(
    frames: &PyReadonlyArray4<'_, T>,
    convert: impl Fn(T) -> f32,
) -> PyResult<(TensorData, [usize; 4])> {
    let (num_frames, height, width, channels) = frames.dims().into_pattern();
    if channels != 3 || frames.is_empty() {
        return Err(PyValueError::new_err(format!(
            "expected frames of shape [frames, height, width, 3], got {:?}",
            frames.shape()
        )));
    }

    let values: Vec<_> = frames
        .as_array()
        .iter()
        .map(|&value| convert(value))
        .collect();
    let rows = TensorData::new(values, [num_frames * height, width * channels]);
    Ok((rows, [num_frames, height, width, channels]))
}

/// Merge the channels into the width, before the values leave the device.
///
/// CUDA copies the last dimension piece by piece. If a piece is only one pixel, that takes longer
/// than running the model.
fn into_rows(frames: Tensor<4>) -> Tensor<2> {
    let [num_frames, height, width, channels] = frames.dims();
    frames.reshape([num_frames * height, width * channels])
}

/// Wait for the device and copy the values to memory.
fn read_floats(output: Tensor<4>) -> PyResult<(Vec<f32>, [usize; 4])> {
    let shape = output.dims();
    into_vec(
        into_rows(output).cast(FloatDType::F32).try_into_data(),
        shape,
    )
}

fn into_vec<T: burn::tensor::Element>(
    data: Result<TensorData, ExecutionError>,
    shape: [usize; 4],
) -> PyResult<(Vec<T>, [usize; 4])> {
    let values = data
        .map_err(runtime_error)?
        .try_into_vec_as()
        .map_err(runtime_error)?;

    Ok((values, shape))
}

fn to_numpy<T: Element>(
    py: Python<'_>,
    (values, shape): (Vec<T>, [usize; 4]),
) -> PyResult<Bound<'_, PyArray4<T>>> {
    values.into_pyarray(py).reshape(shape)
}

fn runtime_error(error: impl Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{Engine, State};
}
