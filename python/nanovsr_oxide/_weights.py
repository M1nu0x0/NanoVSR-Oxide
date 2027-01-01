"""Finds, downloads and identifies the official weights."""

import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import NamedTuple

# A fixed revision, so that an update of the weights can't change the results unnoticed.
_URL = (
    "https://huggingface.co/filippawlicki/nanovsr/resolve/3217dc176cbc30494974237b3309b0b731da3e93"
)

# name -> (file name, SHA-256)
_FILES = {
    "226k": (
        "nanovsr_226k_deploy.safetensors",
        "6b2d93c34cc0d3f094a901cc4e3c8779817e9360db66b20401019d8690753aca",
    ),
    "644k": (
        "nanovsr_644k_deploy.safetensors",
        "d4622485464fe87f497d043804a4e98f3ecb7b6b17d67864570f3a87d8c18eb7",
    ),
    "1.7m": (
        "nanovsr_1.7m_deploy.safetensors",
        "35f874a6c4d947a92797dad1c01922e0c34842706587faa260a965871216021f",
    ),
    "5.4m": (
        "nanovsr_5.4m_deploy.safetensors",
        "bf89839aed02e72b0421c0d76eb7d5960f50ce4c4ad2b8df0f7fb8c47b0256d1",
    ),
    "226k-oneway": (
        "nanovsr_226k_oneway_deploy.safetensors",
        "ed8125550c5c0740e1460c12f07b311f56ddb07fc8b8765cfbee3e60846d5150",
    ),
}

PRETRAINED = tuple(_FILES)
"""The names of the official models."""


class Architecture(NamedTuple):
    num_features: int
    num_blocks: int
    oneway: bool


def find_weights(model: str | os.PathLike[str]) -> Path:
    """Return the path of an official model, downloading it on first use, or of a local file."""
    if model in _FILES:
        return _download(*_FILES[model])

    path = Path(model)
    if not path.is_file():
        names = ", ".join(PRETRAINED)
        raise FileNotFoundError(f"{path} is neither a file nor an official model ({names})")
    return path


def _download(name: str, sha256: str) -> Path:
    path = Path.home() / ".cache" / "nanovsr-oxide" / name
    if path.exists():
        return path

    with urllib.request.urlopen(f"{_URL}/{name}", timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"the download of {name} is corrupt, please try again")

    # Rename at the end, so that an interrupted download is never mistaken for the weights.
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{name}.{os.getpid()}.part")
    partial.write_bytes(data)
    partial.replace(path)
    return path


def read_architecture(path: Path) -> Architecture:
    """Read the size and the kind of a model from the header of its weights."""
    try:
        with path.open("rb") as file:
            header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        num_features = header["feat_extract.rbr_reparam.weight"]["shape"][0]
    except (KeyError, MemoryError, OverflowError, ValueError) as error:
        raise ValueError(
            f"{path} does not hold fused NanoVSR weights, use a *_deploy.safetensors file"
        ) from error

    blocks = {name.split(".")[1] for name in header if name.startswith("forward_net.")}
    oneway = not any(name.startswith("backward_net.") for name in header)
    return Architecture(num_features, len(blocks), oneway)
