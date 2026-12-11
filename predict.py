"""Run the archived YOLO11s detector and the named modules on an image."""

import argparse
import json
from pathlib import Path

from release_rod_detection.dual_scale_candidates import OPERATING_CONFIDENCE
from release_rod_detection.predictor import ReleaseRodDetector, read_image

ROOT = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument(
        "--mode",
        choices=("boundary-refinement", "instance-selection", "combined"),
        default="combined",
    )
    cli.add_argument(
        "--seed", type=int, choices=(17,), default=17, help="Seed of the trained selector head"
    )
    cli.add_argument(
        "--device", help="For example cuda:0 or cpu; default is the available accelerator"
    )
    cli.add_argument("--fast-input", action="store_true",
                     help="Use OpenCV padding and GPU channel conversion for CUDA inference")
    args = cli.parse_args()
    parent = "boundary_contrast" if args.mode in ("boundary-refinement", "combined") else "native"
    weights = ROOT / "weights"
    selector = (
        weights / f"{parent}_missed_instance_selector_seed{args.seed}.pt"
        if args.mode in ("instance-selection", "combined")
        else None
    )
    detector = ReleaseRodDetector(
        weights / f"{parent}_detector_epoch100.pt", selector, args.device, fast_input=args.fast_input
    )
    detections = detector.predict(read_image(args.image))
    print(
        json.dumps(
            dict(
                image=args.image.name,
                mode=args.mode,
                coordinate_format="original pixels [x,y,width,height]",
                confidence_threshold=OPERATING_CONFIDENCE,
                detections=[d for d in detections if d["score"] >= OPERATING_CONFIDENCE],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
