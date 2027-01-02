"""Generate the PyTorch outputs that tests/pytorch_parity.rs compares against.

Needs a clone of https://github.com/filippawlicki/nanovsr, and an environment with its
requirements.txt and safetensors installed.

    python scripts/generate_reference.py ../nanovsr

creates the small random models in tests/fixtures/ and their references. To create the
reference for official weights instead (see the README for where to get them):

    python scripts/generate_reference.py ../nanovsr \
        --weights weights/nanovsr_226k_deploy.safetensors
"""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FIXTURES = Path(__file__).parents[1] / "tests/fixtures"


def save_tiny_weights(architecture, weights):
    """Save a random model that is small enough to commit."""
    model = architecture(num_feat=8, num_blocks=2, deploy=True)
    # Different slopes, so that swapping the two layers can't go unnoticed.
    torch.nn.init.constant_(model.upsample1.prelu.weight, 0.1)
    torch.nn.init.constant_(model.upsample2.prelu.weight, 0.4)
    save_file(model.state_dict(), weights)


def save_reference(weights, clip):
    """Save a clip and the model's output for it next to the weights."""
    from utils import build_model

    model = build_model(load_file(weights)).eval()
    with torch.inference_mode():
        output = model(clip).contiguous()

    path = weights.with_name(f"{weights.stem}_reference.safetensors")
    save_file({"input": clip, "output": output}, path)
    print(f"{path}: {list(clip.shape)} -> {list(output.shape)}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("nanovsr", type=Path, help="clone of the original repository")
    parser.add_argument("--weights", type=Path, help="official *_deploy.safetensors")
    args = parser.parse_args()

    # The original repository is not an installable package, so import it by path.
    sys.path.insert(0, str(args.nanovsr.resolve()))
    torch.manual_seed(0)

    if args.weights:
        save_reference(args.weights, torch.rand(1, 5, 3, 48, 64))
        return

    from models.nanovsr import NanoVSR, NanoVSROneway

    for architecture, name in [(NanoVSR, "tiny"), (NanoVSROneway, "tiny_oneway")]:
        weights = FIXTURES / f"{name}_deploy.safetensors"
        save_tiny_weights(architecture, weights)
        # Odd, different sizes, so that swapping two axes can't go unnoticed.
        save_reference(weights, torch.rand(2, 3, 3, 9, 13))


if __name__ == "__main__":
    main()
