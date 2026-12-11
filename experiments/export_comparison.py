"""Export a trusted epoch-100 comparison checkpoint and verify its predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

from common import PACKAGE
from release_rod_detection.checkpoints import save_detector, load_detector
from release_rod_detection.dual_scale_candidates import image_tensor, square
from release_rod_detection.predictor import read_image


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path, help="Sample image for export equivalence check")
    args = parser.parse_args()
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if saved["epoch"] != 100:
        raise ValueError("Expected the final 100-epoch EMA checkpoint")
    original = saved["model"].float().eval().requires_grad_(False)
    original.names = {0: "release_rod_handle"}
    model_id = save_detector(args.output, original, saved["epoch"])
    restored, restored_id = load_detector(args.output, "cpu")
    assert model_id == restored_id
    # Use a caller-supplied image for export equivalence.
    image = args.image
    example = image_tensor(square(read_image(image))[0], "cpu")
    before = original(example)[0]
    after = restored(example)[0]
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(epoch=saved["epoch"], model_id=model_id, image=image.name,
                   input_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                   source_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   checkpoint_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                   output_shape=list(after.shape), max_abs_error=(before-after).abs().max().item())
    args.receipt.write_text(json.dumps(receipt, indent=2) + chr(10), encoding="utf8")


if __name__ == "__main__":
    main()
