"""Reads and writes video files."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

try:
    import av
    from av.video.reformatter import ColorRange, Colorspace
except ImportError as error:
    raise ImportError(
        "video files need PyAV, install it with: pip install nanovsr-oxide[video]"
    ) from error

_SCALE = 4
_BT709 = 1  # The number of BT.709 in the color tags of a video.

_Image = NDArray[np.uint8]


def upscale_video(
    source: Path,
    target: Path,
    upscale: Callable[[Iterable[_Image]], Iterator[_Image]],
    *,
    crf: int,
) -> None:
    """Write `source` to `target` with every frame passed through `upscale`."""
    if target.exists() and target.samefile(source):
        raise ValueError("the output would overwrite the source")

    # Rename at the end, so that a failure never leaves a broken video behind.
    partial = target.with_name(f"{target.stem}.part{target.suffix}")
    try:
        _upscale_video(source, partial, upscale, crf)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _upscale_video(
    source: Path,
    target: Path,
    upscale: Callable[[Iterable[_Image]], Iterator[_Image]],
    crf: int,
) -> None:
    quarter_turns = _read_quarter_turns(source)

    with av.open(source) as reader, av.open(target, "w") as writer:
        video_in = reader.streams.video[0]
        decoder = video_in.codec_context
        decoder.thread_type = "AUTO"
        audio_in = reader.streams.audio[0] if reader.streams.audio else None

        size = (decoder.width * _SCALE, decoder.height * _SCALE)
        aspect_ratio = decoder.sample_aspect_ratio or Fraction(1)
        if quarter_turns % 2:
            size = size[::-1]
            aspect_ratio = 1 / aspect_ratio

        video_out = writer.add_stream("libx264", rate=video_in.average_rate or 25)
        encoder = video_out.codec_context
        encoder.width, encoder.height = size
        encoder.pix_fmt = "yuv420p"
        encoder.options = {"crf": str(crf)}
        encoder.sample_aspect_ratio = aspect_ratio
        # Keeps the exact time of every frame, also when they are not evenly spaced.
        encoder.time_base = video_in.time_base
        # Players assume BT.709 for HD video, whatever the source was.
        encoder.colorspace = encoder.color_primaries = encoder.color_trc = _BT709
        encoder.color_range = ColorRange.MPEG
        audio_out = writer.add_stream_from_template(audio_in) if audio_in else None

        # The model returns the frames later than it reads them, so remember when they are shown.
        times: deque[tuple[int | None, Fraction | None]] = deque()

        def read_frames() -> Iterator[_Image]:
            for packet in reader.demux([s for s in (video_in, audio_in) if s]):
                if packet.stream is audio_in:
                    if packet.dts is not None:
                        packet.stream = audio_out
                        writer.mux(packet)
                    continue
                for frame in packet.decode():
                    times.append((frame.pts, frame.time_base))
                    yield np.rot90(frame.to_ndarray(format="rgb24"), quarter_turns)

        for image in upscale(read_frames()):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(
                format="yuv420p", dst_colorspace=Colorspace.ITU709
            )
            frame.pts, frame.time_base = times.popleft()
            writer.mux(video_out.encode(frame))
        writer.mux(video_out.encode(None))


def _read_quarter_turns(source: Path) -> int:
    """How often to rotate the frames to the left. Phones save upright videos lying down."""
    with av.open(source) as reader:
        if not reader.streams.video:
            raise ValueError(f"{source} has no video")
        return round(next(reader.decode(video=0)).rotation / 90)
