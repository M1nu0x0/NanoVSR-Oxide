use std::path::Path;

use burn::{
    prelude::*,
    store::{
        FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
        SafetensorsStoreError,
    },
};

use crate::model::NanoVsr;

impl NanoVsr {
    /// Load the official fused weights (`*_deploy.safetensors`).
    ///
    /// The weights are converted to the default float type of the model's device, so configure the
    /// device with `f16` before creating the model to run in half precision.
    ///
    /// # Errors
    ///
    /// Returns an error if the file can't be read, or if its tensors don't match the model, for
    /// example because it holds the weights of another model size.
    pub fn load_safetensors(
        mut self,
        path: impl AsRef<Path>,
    ) -> Result<Self, SafetensorsStoreError> {
        let device = self.devices().into_iter().next().unwrap_or_default();
        let dtype = device.settings().float_dtype.into();

        let mut store = SafetensorsStore::from_file(path.as_ref())
            .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(dtype)))
            .with_key_remapping(r"\.rbr_reparam\.", ".conv.")
            .with_key_remapping(r"\.prelu\.weight$", ".activation.alpha");
        let result = self.load_from(&mut store)?;

        // Burn only reports these. Without this check, the weights of a deeper model would load
        // into a shallower one and silently give wrong results.
        if !result.unused.is_empty() {
            return Err(SafetensorsStoreError::ValidationFailed(format!(
                "tensors without a matching parameter in the model: {}",
                result.unused.join(", ")
            )));
        }

        Ok(self)
    }
}
