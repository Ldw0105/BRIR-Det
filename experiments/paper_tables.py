"""Export Tables 1, 4 and 5 and Figure 5 timing data from the paper records."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "YOLOv8s": "yolov8s_1",
    "YOLO11s": "yolo11s_1",
    "BRIR-Det": "complete_method_2",
}
ABLATIONS = {
    "BRIR-Det w/o BCR": "instance_selection_2",
    "BRIR-Det w/o DSIR": "boundary_refinement_2",
    "BRIR-Det (full)": "complete_method_2",
}


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def export(evaluation, timing, output):
    output.mkdir(parents=True, exist_ok=True)
    with (ROOT / "dataset/manifest.csv").open(encoding="utf-8-sig") as stream:
        manifest = list(csv.DictReader(stream))
    splits = []
    for key, label in [("train", "Training"), ("val", "Validation"), ("test", "Test")]:
        images = [r for r in manifest if r["split"] == key]
        boxes = [int(r["boxes"]) for r in images if r["variant"] == "original"]
        splits.append([label, len(boxes), sum(boxes), boxes.count(0),
                       len(images) - len(boxes), len(images)])
    write_csv(output / "table1_dataset.csv",
              ["Split", "Original images", "Handles", "Empty originals", "Offline variants", "Images used"], splits)
    for filename, configurations, ablation in [
        ("table4_comparison.csv", MODELS, False),
        ("table5_ablation.csv", ABLATIONS, True),
    ]:
        columns = ["Configuration" if ablation else "Model", "mAP50–95 (%) ↑"]
        if ablation:
            columns.append("AP95 (%) ↑")
        rows = []
        for label, stem in configurations.items():
            record = json.loads((evaluation / f"{stem}_test_metrics.json").read_bytes())
            row = [label, f"{100 * record['ap']:.3f}"]
            if ablation:
                row.append(f"{100 * record['ap95']:.3f}")
            rows.append(row + [record["fn"], record["fp"]])
        write_csv(output / filename, columns + ["FN ↓", "FP ↓"], rows)

    protocol = json.loads((timing / "protocol.json").read_bytes())
    image_ids = protocol["image_ids"]
    if len(set(image_ids)) != 30 or protocol["repetitions"] != 3:
        raise ValueError("Figure 5 requires three rounds on the same 30 validation images")
    times = []
    for label, stem in MODELS.items():
        records = json.loads((timing / f"{stem}_raw.json").read_bytes())
        if len(records) != 90 or any(
            sorted(r["image_id"] for r in records if r["repeat"] == n) != sorted(image_ids)
            for n in range(1, 4)
        ):
            raise ValueError(f"Incomplete timing series for {label}")
        times.append([label, f"{median(r['ms'] for r in records):.2f}"])
    write_csv(output / "figure5_latency.csv", ["Model", "Median (ms)"], times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=ROOT / "results/evaluation")
    parser.add_argument("--timing", type=Path, default=ROOT / "results/timing")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/reproduced/tables")
    args = parser.parse_args()
    export(args.evaluation, args.timing, args.output)
