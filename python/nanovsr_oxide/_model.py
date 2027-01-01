import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from ._clips import split_into_clips
from ._core import Engine
from ._weights import find_weights, read_architecture

_Pixel = TypeVar("_Pixel", np.uint8, np.float32)


class NanoVSR:
    """A NanoVSR model that upscales video 4x.

    Frames are RGB arrays of shape `[height, width, 3]`, either `uint8` or `float32` in `[0, 1]`.
    The output has the type of the input.

    Args:
        model: The name of an official model (see `PRETRAINED`), which is downloaded on first use,
            or the path of a `*_deploy.safetensors` file. `226k-oneway` only looks at past frames,
            so it suits live streams. The others also look at future frames.
        device: `auto`, `cpu`, `vulkan`, `metal` or `cuda`. Which ones exist depends on the build.
        half: Use half precision. It is faster and looks the same. By default, it is used on every
            GPU that supports it.
    """

    def __init__(
        self,
        model: str | os.PathLike[str] = "644k",
        *,
        device: str = "auto",
        half: bool | None = None,
    ) -> None:
        weights = find_weights(model)
        architecture = read_architecture(weights)
        self._engine = Engine(weights, *architecture, device, half)
        self._oneway = architecture.oneway

    @property
    def device(self) -> str:
        """The device the model runs on."""
        return self._engine.device_name

    @property
    def half(self) -> bool:
        """Whether the model runs in half precision."""
        return self._engine.half

    @property
    def oneway(self) -> bool:
        """Whether the model only looks at past frames."""
        return self._oneway

    def __repr__(self) -> str:
        return f"NanoVSR(device={self.device!r}, half={self.half}, oneway={self.oneway})"

    def upscale(self, clip: NDArray[_Pixel]) -> NDArray[_Pixel]:
        """Upscale a clip of shape `[frames, height, width, 3]` in one go.

        Memory use grows with the number of frames. Use `stream` for long videos.
        """
        output, _ = self._engine.upscale(clip)
        return output

    def stream(
        self, frames: Iterable[NDArray[_Pixel]], *, clip_size: int = 15, overlap: int = 5
    ) -> Iterator[NDArray[_Pixel]]:
        """Upscale any number of frames, one after the other.

        A unidirectional model returns every frame before it reads the next one. The other models
        look at future frames, so they work in clips and lag behind by up to
        `clip_size + overlap` frames.

        Args:
            clip_size: The number of frames to upscale at once. Ignored by unidirectional models.
            overlap: The number of extra frames to look at on both sides of a clip. Without them,
                the quality drops where two clips meet. Ignored by unidirectional models.
        """
        if clip_size < 1 or overlap < 0:
            raise ValueError("clip_size must be at least 1, and overlap at least 0")
        # Separate generators, so that wrong arguments fail here and not at the first frame.
        return (
            self._stream_oneway(frames)
            if self.oneway
            else self._stream_clips(frames, clip_size, overlap)
        )

    def _stream_oneway(self, frames: Iterable[NDArray[_Pixel]]) -> Iterator[NDArray[_Pixel]]:
        state = None
        for frame in frames:
            output, state = self._engine.upscale(frame[np.newaxis], state)
            yield output[0]

    def _stream_clips(
        self, frames: Iterable[NDArray[_Pixel]], clip_size: int, overlap: int
    ) -> Iterator[NDArray[_Pixel]]:
        for clip, keep in split_into_clips(frames, clip_size, overlap):
            yield from self.upscale(np.stack(clip))[keep]

    def predict(
        self,
        source: str | os.PathLike[str],
        output: str | os.PathLike[str] | None = None,
        *,
        clip_size: int = 15,
        overlap: int = 5,
        crf: int = 18,
    ) -> Path:
        """Upscale a video file, and keep its audio and timing. Needs the `video` extra.

        Args:
            source: The video to upscale.
            output: Where to save the result. By default `<source>_x4.mp4`, next to the source.
            clip_size: See `stream`.
            overlap: See `stream`.
            crf: The H.264 quality. Lower is better and gives larger files.

        Returns:
            The path of the result.
        """
        from ._video import upscale_video

        source = Path(source)
        output = source.with_name(f"{source.stem}_x4.mp4") if output is None else Path(output)
        upscale_video(
            source,
            output,
            lambda frames: self.stream(frames, clip_size=clip_size, overlap=overlap),
            crf=crf,
        )
        return output
