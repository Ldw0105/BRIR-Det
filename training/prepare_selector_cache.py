"""Rebuild the selector's training inputs from a detector and three unseen-block fold predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics.utils.ops import xywh2xyxy

from release_rod_detection.checkpoints import load_detector, save_atomic
from release_rod_detection.dual_scale_candidates import CandidatePool, DualScaleCandidates, NATIVE_SIZE
from release_rod_detection.dual_scale_missed_instance_selection import parent_explanation, shifted
from release_rod_detection.predictor import read_image
from .train_instance_selector import SHIFTS, SLOTS, digest


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def background_strip(image, boxes):
    if len(boxes) == 0:
        return None
    height, width = image.shape[:2]
    x0, y0 = np.floor(boxes[:, :2].min(0) - 1).astype(int)
    x1, y1 = np.ceil(boxes[:, 2:].max(0) + 1).astype(int)
    strips = [(0, 0, x0, height), (x1, 0, width, height), (0, 0, width, y0), (0, y1, width, height)]
    strips = [
        s
        for s in strips
        if s[0] >= 0
        and s[1] >= 0
        and s[2] <= width
        and s[3] <= height
        and min(s[2] - s[0], s[3] - s[1]) >= 32
    ]
    if not strips:
        return None
    rect = tuple(int(v) for v in max(strips, key=lambda s: (s[2] - s[0]) * (s[3] - s[1])))
    intersection = (
        (np.minimum(boxes[:, 2:], rect[2:]) - np.maximum(boxes[:, :2], rect[:2])).clip(0).prod(-1)
    )
    if intersection.any():
        raise ValueError("A background crop intersects a training annotation")
    left, top, right, bottom = rect
    return np.ascontiguousarray(image[top:bottom, left:right]), rect


@torch.inference_mode()
def encode(extractor, image, yolo_boxes):
    geom, views = extractor.views(image)
    features = extractor.features(views)
    w, h, side, ox, oy = geom
    # Keep the historical float32 coordinate transformations when deriving IoU targets.
    device = features.device
    entries = torch.as_tensor(yolo_boxes, dtype=torch.float32, device=device).reshape(-1, 5)
    if len(entries) > SLOTS or (entries[:, 0] != 0).any():
        raise ValueError(
            "The archived selector supports one class and at most two instances per training image"
        )
    pixel_scale = entries.new_tensor([w, h, w, h])
    offset = entries.new_tensor([ox, oy, ox, oy])
    input_gt = (xywh2xyxy(entries[:, 1:] * pixel_scale) + offset) * (NATIVE_SIZE / side)
    truth = (input_gt * (side / NATIVE_SIZE) - offset) / pixel_scale
    boxes = torch.cat([v.box for v in views])
    scores = torch.cat([v.probability for v in views])
    grid = torch.cat([v.grid for v in views])
    valid = torch.cat([v.valid for v in views])
    count = int(valid.sum())
    selection = CandidatePool(grid, scores, geom)
    retained = torch.as_tensor(selection.retained, device=device, dtype=torch.long)
    # Pad to the two original 300-proposal views and the two configured selection steps.
    n = len(valid)
    arr = dict(
        box=torch.zeros(n, 4),
        iou=torch.zeros(n, SLOTS),
        context=torch.zeros(len(SHIFTS), n, 2),
        matched=torch.zeros(len(SHIFTS), SLOTS, dtype=torch.bool),
        objects=torch.zeros(SLOTS, dtype=torch.bool),
    )
    arr["box"][:count] = boxes[valid].cpu()
    arr["objects"][: len(truth)] = True
    if len(truth):
        arr["iou"][:count, : len(truth)] = box_iou(boxes, truth).nan_to_num()[valid].cpu()
    for index, shift in enumerate(SHIFTS):
        context, covered = parent_explanation(boxes, shifted(scores, shift), retained, truth)
        arr["context"][index, :count] = context[valid].cpu()
        arr["matched"][index, : len(truth)] = covered.cpu()
    return features[valid].cpu(), scores[valid].cpu(), arr, (truth * pixel_scale).cpu().numpy()


def build(manifest, parent, fold_file, output, device):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    all_ids = {r["image_id"] for r in rows}
    if len(rows) != len(all_ids) or not rows:
        raise ValueError("Training manifest requires nonempty, unique image identifiers")
    folds = json.loads(fold_file.read_text(encoding="utf8"))
    if len(folds) != 3:
        raise ValueError("Expected the three folds of the original protocol")
    sources = [(parent, rows, "parent", None)]
    seen = set()
    for fold in folds:
        scope_path = fold_file.parent / fold["scope"]
        scope = json.loads(scope_path.read_text(encoding="utf-8-sig"))
        fit, held = set(scope["fitting"]), set(scope["held_out"])
        if not held or fit & held or fit | held != all_ids or held & seen:
            raise ValueError("Invalid or overlapping fold membership")
        fit_rows = [r for r in rows if r["image_id"] in fit]
        held_rows = [r for r in rows if r["image_id"] in held]
        for key in ("block", "parent_image_id"):
            if {r[key] for r in fit_rows} & {r[key] for r in held_rows}:
                raise ValueError(f"A held-out {key} also participates in fitting")
        sources.append(
            (fold_file.parent / fold["detector"], held_rows, "out_of_fold", fold.get("model_id"))
        )
        seen.update(held)
    if seen != all_ids:
        raise ValueError("Fold predictions must cover the entire original training split")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty cache directory")
    (output / "set").mkdir(parents=True, exist_ok=True)
    members = []
    all_features = []
    all_scores = []
    labels = []
    source_models = []

    def append_observation(detector, row, frame, gt, source, rect=None):
        features, probabilities, targets, original_boxes = encode(detector, frame, gt)
        all_features.append(features)
        all_scores.append(probabilities)
        labels.append(targets)
        members.append(
            dict(
                image=row["image_id"],
                source=source,
                group=row["sample_group_id"],
                block=row["block"],
                background_rect=rect,
                boxes=len(gt),
                valid_candidates=len(features),
            )
        )
        return original_boxes

    for checkpoint, subset, source, expected_id in sources:
        model, model_id = load_detector(checkpoint, device)
        if expected_id is not None and model_id != expected_id:
            raise ValueError("Fold detector does not match the recorded training scope")
        source_models.append(model_id)
        detector = DualScaleCandidates(model)
        for row in subset:
            image_path = manifest.parent / row["image"]
            label_path = manifest.parent / row["label"]
            if (
                digest(image_path) != row["image_sha256"]
                or digest(label_path) != row["label_sha256"]
            ):
                raise ValueError("An input differs from the audited manifest: " + row["image_id"])
            image = read_image(image_path)
            annotation = [
                list(map(float, line.split()))
                for line in label_path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            boxes = append_observation(detector, row, image, annotation, source)
            if row["variant"] == "original":
                strip = background_strip(image, boxes)
                if strip is not None:
                    crop, bounds = strip
                    append_observation(detector, row, crop, [], source + "_background", bounds)
        del detector, model
    save_atomic(output / "train.pt", dict(x=torch.cat(all_features), p=torch.cat(all_scores)))
    save_atomic(
        output / "set/labels.pt",
        {name: torch.stack([e[name] for e in labels]) for name in labels[0]},
    )
    save_json(output / "bank_members.json", members)
    common = dict(parent=source_models[0], members=digest(output / "bank_members.json"))
    save_json(
        output / "bank.json",
        dict(**common, bank=digest(output / "train.pt"), fold_detectors=source_models[1:]),
    )
    save_json(
        output / "set/labels.json",
        dict(**common, base=digest(output / "bank.json"), labels=digest(output / "set/labels.pt")),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument(
        "--folds",
        type=Path,
        required=True,
        help="JSON list with a portable detector and training-scope path for each fold",
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    build(args.manifest, args.parent, args.folds, args.output, args.device)


if __name__ == "__main__":
    main()
