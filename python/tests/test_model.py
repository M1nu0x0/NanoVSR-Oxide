"""Compares the package with the PyTorch reference of the Rust tests."""

from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from nanovsr_oxide import NanoVSR

FIXTURES = Path(__file__).parents[2] / "tests/fixtures"
BIDIRECTIONAL = FIXTURES / "tiny_deploy.safetensors"
ONEWAY = FIXTURES / "tiny_oneway_deploy.safetensors"


def reference(weights):
    """The first clip of the reference and its expected output, as [frames, height, width, 3]."""
    tensors = load_file(weights.with_name(f"{weights.stem}_reference.safetensors"))
    clip, expected = (tensors[name][0].transpose(0, 2, 3, 1) for name in ("input", "output"))
    return clip, expected.clip(0, 1)


@pytest.fixture(scope="module", params=["cpu", "auto"])
def device(request):
    return request.param


@pytest.mark.parametrize(("half", "tolerance"), [(False, 5e-3), (None, 1e-2)])
@pytest.mark.parametrize("weights", [BIDIRECTIONAL, ONEWAY], ids=["bidirectional", "oneway"])
def test_matches_pytorch(weights, half, tolerance, device):
    clip, expected = reference(weights)
    model = NanoVSR(weights, device=device, half=half)

    assert model.oneway == (weights == ONEWAY)
    np.testing.assert_allclose(model.upscale(clip), expected, rtol=0, atol=tolerance)


def test_bytes_match_floats():
    clip = (reference(BIDIRECTIONAL)[0] * 255).round().astype(np.uint8)
    model = NanoVSR(BIDIRECTIONAL, device="cpu")
    floats = model.upscale(clip.astype(np.float32) / 255)
    output = model.upscale(clip)

    assert output.dtype == np.uint8
    np.testing.assert_allclose(output, floats * 255, rtol=0, atol=0.51)


def test_accepts_any_memory_layout():
    clip, _ = reference(BIDIRECTIONAL)
    model = NanoVSR(BIDIRECTIONAL, device="cpu")
    flipped = clip[:, :, ::-1]

    np.testing.assert_array_equal(model.upscale(flipped), model.upscale(flipped.copy()))


def test_oneway_stream_equals_clip_and_never_waits():
    clip, _ = reference(ONEWAY)
    model = NanoVSR(ONEWAY, device="cpu")
    num_read = 0

    def frames():
        nonlocal num_read
        for frame in clip:
            num_read += 1
            yield frame

    outputs = []
    for output in model.stream(frames()):
        outputs.append(output)
        assert num_read == len(outputs)

    np.testing.assert_allclose(np.stack(outputs), model.upscale(clip), rtol=0, atol=1e-5)


def test_bidirectional_stream_with_full_overlap_equals_clip():
    rng = np.random.default_rng(0)
    clip = rng.random((9, 8, 12, 3), dtype=np.float32)
    model = NanoVSR(BIDIRECTIONAL, device="cpu")
    whole = model.upscale(clip)

    def error(overlap):
        return np.abs(np.stack(list(model.stream(clip, clip_size=3, overlap=overlap))) - whole)

    assert error(overlap=9).max() < 1e-5
    assert error(overlap=2).mean() < error(overlap=0).mean()


@pytest.mark.parametrize("shape", [(1, 8, 8, 4), (0, 8, 8, 3), (1, 0, 8, 3)])
def test_rejects_wrong_shapes(shape):
    model = NanoVSR(BIDIRECTIONAL, device="cpu")
    with pytest.raises(ValueError, match="expected frames of shape"):
        model.upscale(np.zeros(shape, np.float32))


def test_rejects_a_stream_that_changes_size():
    model = NanoVSR(ONEWAY, device="cpu")
    frames = [np.zeros((8, 8, 3), np.uint8), np.zeros((8, 12, 3), np.uint8)]
    with pytest.raises(ValueError, match="same size"):
        list(model.stream(frames))


def test_rejects_wrong_arguments(tmp_path):
    with pytest.raises(FileNotFoundError, match="official model"):
        NanoVSR("missing")
    with pytest.raises(ValueError, match="unknown device"):
        NanoVSR(BIDIRECTIONAL, device="toaster")
    with pytest.raises(ValueError, match="half precision"):
        NanoVSR(BIDIRECTIONAL, device="cpu", half=True)
    with pytest.raises(ValueError, match="clip_size"):
        NanoVSR(BIDIRECTIONAL, device="cpu").stream([], clip_size=0)

    other = tmp_path / "other.safetensors"
    other.write_bytes(b"not weights")
    with pytest.raises(ValueError, match="fused NanoVSR weights"):
        NanoVSR(other)
