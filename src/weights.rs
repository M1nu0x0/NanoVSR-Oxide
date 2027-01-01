use std::path::Path;

use burn::{
    prelude::*,
    store::{
        FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
        SafetensorsStoreError,
    },
    tensor::FloatDType,
};

use crate::{NanoVsr, NanoVsrOneway};

impl NanoVsr {
    /// Load the official fused weights (`*_deploy.safetensors`).
    ///
    /// The weights are converted to the default float type of the model's device. Use
    /// [`load_safetensors_as`](Self::load_safetensors_as) to choose another one.
    ///
    /// # Errors
    ///
    /// Returns an error if the file can't be read, or if its tensors don't match the model, for
    /// example because it holds the weights of another model size.
    pub fn load_safetensors(self, path: impl AsRef<Path>) -> Result<Self, SafetensorsStoreError> {
        let dtype = default_float_dtype(&self);
        self.load_safetensors_as(path, dtype)
    }

    /// Load the official fused weights, converted to the given float type.
    ///
    /// The input has to be of the same type. The default float type of a device can only be set
    /// once, but this allows models of different precision side by side.
    ///
    /// # Errors
    ///
    /// See [`load_safetensors`](Self::load_safetensors).
    pub fn load_safetensors_as(
        self,
        path: impl AsRef<Path>,
        dtype: FloatDType,
    ) -> Result<Self, SafetensorsStoreError> {
        load_safetensors(self, path.as_ref(), dtype)
    }
}

impl NanoVsrOneway {
    /// Load the official fused weights (`nanovsr_226k_oneway_deploy.safetensors`).
    ///
    /// Works like [`NanoVsr::load_safetensors`].
    ///
    /// # Errors
    ///
    /// Returns an error if the file can't be read, or if its tensors don't match the model, for
    /// example because it holds the weights of a bidirectional model.
    pub fn load_safetensors(self, path: impl AsRef<Path>) -> Result<Self, SafetensorsStoreError> {
        let dtype = default_float_dtype(&self);
        self.load_safetensors_as(path, dtype)
    }

    /// Load the official fused weights, converted to the given float type.
    ///
    /// Works like [`NanoVsr::load_safetensors_as`].
    ///
    /// # Errors
    ///
    /// See [`load_safetensors`](Self::load_safetensors).
    pub fn load_safetensors_as(
        self,
        path: impl AsRef<Path>,
        dtype: FloatDType,
    ) -> Result<Self, SafetensorsStoreError> {
        load_safetensors(self, path.as_ref(), dtype)
    }
}

fn default_float_dtype(model: &impl Module) -> FloatDType {
    let device = model.devices().into_iter().next().unwrap_or_default();
    device.settings().float_dtype
}

fn load_safetensors<M: ModuleSnapshot>(
    mut model: M,
    path: &Path,
    dtype: FloatDType,
) -> Result<M, SafetensorsStoreError> {
    let mut store = SafetensorsStore::from_file(path)
        .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(dtype.into())))
        .with_key_remapping(r"^(fusion|upsample\d|conv_last)\.", "reconstruction.$1.")
        .with_key_remapping(r"\.rbr_reparam\.", ".conv.")
        .with_key_remapping(r"\.prelu\.weight$", ".activation.alpha");
    let result = model.load_from(&mut store)?;

    // Burn only reports these. Without this check, the weights of a deeper model would load into
    // a shallower one and silently give wrong results.
    if !result.unused.is_empty() {
        return Err(SafetensorsStoreError::ValidationFailed(format!(
            "tensors without a matching parameter in the model: {}",
            result.unused.join(", ")
        )));
    }

    Ok(model)
}
