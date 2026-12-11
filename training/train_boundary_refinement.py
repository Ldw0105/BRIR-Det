"""Fit the boundary-contrast detector using the single-class YOLO11s research recipe."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
import ultralytics
import ultralytics.data.augment as augmentation
from ultralytics.models.yolo.detect.train import DetectionTrainer
from release_rod_detection.checkpoints import save_detector
from release_rod_detection.detector_integration import attach_boundary_contrast_refiner
from .detector_inputs import DeterministicHalfScale, OrderedPrefetch, cache_decoded, install


class IdentityAugmentation:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, labels):
        return labels


class BoundaryRefinementTrainer(DetectionTrainer):
    def __init__(self, overrides):
        super().__init__(overrides=overrides)
        self.add_callback("on_train_start", self.configure_precision)
        self.add_callback("on_train_epoch_start", self.update_augmentation_epoch)
        self.add_callback("on_fit_epoch_end", self.save_final_detector)

    def get_model(self, cfg=None, weights=None, verbose=True):
        return attach_boundary_contrast_refiner(super().get_model(cfg, weights, verbose))

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            self.half_scale = DeterministicHalfScale(fold=1)
            install(dataset, self.half_scale)
        cache_decoded(dataset, copy_for_augmentation=mode == "train")
        return dataset

    def configure_precision(self, trainer):
        if self.amp:
            self.scaler = torch.amp.GradScaler(
                "cuda", init_scale=32.0, growth_interval=1_000_000_000
            )
        self.train_loader = OrderedPrefetch(self.train_loader)

    def update_augmentation_epoch(self, trainer):
        self.half_scale.epoch = self.epoch + 1

    def validate(self):
        original_amp = self.amp
        self.amp = False
        try:
            return super().validate()
        finally:
            self.amp = original_amp

    def save_final_detector(self, trainer):
        if self.epoch + 1 == self.epochs:
            model = deepcopy(self.ema.ema).cpu().float()
            save_detector(
                self.save_dir / f"boundary_contrast_detector_epoch{self.epochs}.pt",
                model,
                self.epochs,
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path, help="Single-class YOLO dataset YAML")
    cli.add_argument("--pretrained", required=True, type=Path, help="Initial YOLO11s COCO weights")
    cli.add_argument("--output", required=True, type=Path, help="New training run directory")
    cli.add_argument("--device", default="0", help="GPU index")
    args = cli.parse_args()
    if ultralytics.__version__ != "8.3.221":
        cli.error("Install ultralytics==8.3.221 (see requirements.txt)")
    if not args.data.is_file() or not args.pretrained.is_file():
        cli.error("The data YAML and pretrained checkpoint must exist")
    run = args.output.resolve()
    if run.exists() and any(run.iterdir()):
        cli.error("Choose an empty run directory to preserve existing checkpoints")
    config = json.loads(Path(__file__).with_name("detector_recipe.json").read_text(encoding="utf8"))
    config.update(
        model=str(args.pretrained.resolve()),
        data=str(args.data.resolve()),
        project=str(run.parent),
        name=run.name,
        exist_ok=True,
        device=args.device,
    )
    old_transform = augmentation.Albumentations
    augmentation.Albumentations = IdentityAugmentation
    try:
        BoundaryRefinementTrainer(config).train()
    finally:
        augmentation.Albumentations = old_transform


if __name__ == "__main__":
    main()
