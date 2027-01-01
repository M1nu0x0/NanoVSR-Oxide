"""4x video super-resolution with NanoVSR, without PyTorch."""

from ._model import NanoVSR
from ._weights import PRETRAINED

__all__ = ["PRETRAINED", "NanoVSR"]
