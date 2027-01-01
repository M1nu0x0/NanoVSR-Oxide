import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from nanovsr_oxide import NanoVSR
from nanovsr_oxide._video import upscale_video

TINY_WEIGHTS = Path(__file__).parents[2] / "tests/fixtures/tiny_deploy.safetensors"
COLORS = np.array([[200, 40, 40], [40, 160, 60], [50, 60, 200], [128, 128, 128]], np.uint8)
# Not evenly spaced, like the frames of a phone video.
TIMES = [0, 40, 75, 200, 240, 290, 320, 400]


def nearest(frames):
    """Stands in for the model."""
    return (frame.repeat(4, 0).repeat(4, 1) for frame in frames)


@pytest.fixture
def source(tmp_path):
    """A video of four color bars with a tone."""
    path = tmp_path / "source.mp4"
    image = COLORS.repeat(16, 0)[np.newaxis].repeat(48, 0)

    with av.open(path, "w") as writer:
        video = writer.add_stream("libx264", rate=25, width=64, height=48, pix_fmt="yuv420p")
        video.codec_context.options = {"crf": "1"}
        video.codec_context.time_base = Fraction(1, 1000)
        audio = writer.add_stream("aac", rate=48000)
        for time in TIMES:
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = time, Fraction(1, 1000)
            writer.mux(video.encode(frame))
        writer.mux(video.encode(None))
        tone = np.sin(np.arange(19200) / 20, dtype=np.float32)[np.newaxis]
        sound = av.AudioFrame.from_ndarray(tone, format="fltp", layout="mono")
        sound.sample_rate, sound.pts = 48000, 0
        writer.mux(audio.encode(sound))
        writer.mux(audio.encode(None))
    return path


def test_keeps_timing_colors_and_audio(source, tmp_path):
    target = tmp_path / "target.mp4"
    upscale_video(source, target, nearest, crf=1)

    with av.open(target) as reader:
        frames = list(reader.decode(video=0))
        assert [round(frame.time * 1000) for frame in frames] == TIMES
        assert (frames[0].width, frames[0].height) == (256, 192)
        image = frames[0].to_ndarray(format="rgb24")
        np.testing.assert_allclose(image[96, 32::64], COLORS, rtol=0, atol=4)

    def packets(path):
        with av.open(path) as reader:
            return [bytes(packet) for packet in reader.demux(audio=0) if packet.size]

    assert packets(target) == packets(source)


def test_predict_names_the_output_after_the_source(source):
    output = NanoVSR(TINY_WEIGHTS, device="cpu").predict(source, clip_size=3, overlap=1)

    assert output == source.with_name("source_x4.mp4")
    with av.open(output) as reader:
        assert len(list(reader.decode(video=0))) == len(TIMES)


def test_never_overwrites_the_source(source):
    before = source.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        upscale_video(source, source, nearest, crf=18)
    assert source.read_bytes() == before


def test_failure_leaves_no_file(source, tmp_path):
    def fail(frames):
        yield from nearest([next(frames)])
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        upscale_video(source, tmp_path / "target.mp4", fail, crf=18)
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("degrees", [90, 180, 270])
def test_rotates_like_ffmpeg(source, tmp_path, degrees):
    rotated, expected = tmp_path / "rotated.mp4", tmp_path / "expected.mp4"
    ffmpeg = ["ffmpeg", "-loglevel", "error"]
    subprocess.run(
        [*ffmpeg, "-display_rotation", str(degrees), "-i", source, "-c", "copy", rotated],
        check=True,
    )
    subprocess.run([*ffmpeg, "-i", rotated, "-crf", "1", expected], check=True)
    target = tmp_path / "target.mp4"
    upscale_video(rotated, target, nearest, crf=1)

    def first_frame(path):
        with av.open(path) as reader:
            return next(reader.decode(video=0)).to_ndarray(format="rgb24")

    # Compare the centers of the color bars.
    output, expected = first_frame(target)[2::4, 2::4], first_frame(expected)
    assert output.shape == expected.shape
    np.testing.assert_allclose(output[8::16, 8::16], expected[8::16, 8::16], rtol=0, atol=6)
