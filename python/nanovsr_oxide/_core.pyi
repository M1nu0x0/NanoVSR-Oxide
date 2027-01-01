import os
from typing import Any, TypeVar, final

import numpy as np
from numpy.typing import NDArray

_Pixel = TypeVar("_Pixel", np.uint8, np.float32)

@final
class State: ...

@final
class Engine:
    def __new__(
        cls,
        weights: str | os.PathLike[str],
        num_features: int,
        num_blocks: int,
        oneway: bool,
        device: str,
        half: bool | None,
    ) -> Engine: ...
    @property
    def device_name(self) -> str: ...
    @property
    def half(self) -> bool: ...
    def upscale(
        self, frames: NDArray[_Pixel], state: State | None = None
    ) -> tuple[NDArray[_Pixel], State | None]: ...

def __getattr__(name: str) -> Any: ...
