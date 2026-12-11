# BRIR-Det

Official PyTorch implementation of **BRIR-Det: Boundary Refinement and Instance Recovery for Freight Wagon Brake Release Rod Handle Detection** by Dawei Li, Quangui Yin, Yihang Liu, and Runmei Li.

BRIR-Det detects the loop-shaped handle of a freight wagon brake release rod in cluttered underframe imagery. Built on YOLO11s, **Boundary Contrast Refinement (BCR)** compares local features sampled immediately inside and outside each candidate box edge against interior references to refine side coordinates. **Dual-Scale Instance Recovery (DSIR)** uses cross-scale candidate agreement and coverage by retained detections to identify and rescore handles missed at the operating confidence threshold.

## Data availability and confidentiality notice

The freight wagon brake release rod dataset, bounding-box annotations, split manifests, and dataset-derived training caches used in the paper are **not publicly released** due to confidentiality and proprietary restrictions from the railway data provider. This repository provides the **model architecture, training, inference, and evaluation source code** only.

## Repository structure

| Directory / File | Contents |
| --- | --- |
| [release_rod_detection/](release_rod_detection) | Core implementations of BCR (`boundary_contrast_refinement.py`), YOLO11s integration (`detector_integration.py`), dual-scale candidate extraction (`dual_scale_candidates.py`), DSIR (`dual_scale_missed_instance_selection.py`), checkpoint I/O (`checkpoints.py`), and end-to-end predictor (`predictor.py`). |
| [training/](training) | Joint detector + BCR training (`train_boundary_refinement.py`), online deterministic half-scale augmentation (`detector_inputs.py`), training recipe (`detector_recipe.json`), out-of-fold candidate cache builder (`prepare_selector_cache.py`), and DSIR selector training (`train_instance_selector.py`). |
| [experiments/](experiments) | Evaluation and latency benchmarking (`evaluate.py`), baseline training (`train_comparison.py`), operating-point matching (`matching.py`), and table export (`paper_tables.py`). |
| [predict.py](predict.py) | Single-image inference CLI supporting `combined` (full BRIR-Det), `boundary-refinement` (BCR only), and `instance-selection` (DSIR only) modes. |
| [requirements.txt](requirements.txt) | Python dependency specification (Ultralytics `8.3.221`, PyTorch `2.7.1`, OpenCV `4.11.0`, `pycocotools`). |

## Installation

The paper's timing benchmark used Python 3.10.8, PyTorch 2.7.1, torchvision 0.22.1, CUDA 12.6, Ultralytics 8.3.221, and OpenCV 4.11.0. In a Python 3.10 environment:

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## Expected dataset format (for your own data)

To train or evaluate BRIR-Det on your own single-class detection dataset, organize files in standard YOLO format with a `dataset/data.yaml` file:

```yaml
train: train.txt
val: val.txt
test: test.txt
names:
  0: release_rod_handle
```

Each label `.txt` file contains one bounding box per line in normalized YOLO format (`class_id cx cy w h`, with `class_id = 0`; an empty `.txt` file indicates a background-only image). For DSIR cache construction (`training/prepare_selector_cache.py`), provide a `manifest.csv` listing `split, sample_group_id, block, image_id, parent_image_id, variant, boxes, image, label, image_sha256, label_sha256` and three non-overlapping capture-block fold definitions.

## Training and inference

### 1. Train detector with BCR (Stage 1, 100 epochs)

```sh
python -m training.train_boundary_refinement \
  --data path/to/data.yaml \
  --pretrained path/to/yolo11s.pt \
  --output runs/boundary
```

### 2. Build out-of-fold dual-scale candidate cache and train DSIR selector (Stage 2, 28 epochs)

```sh
python -m training.prepare_selector_cache \
  --manifest path/to/manifest.csv \
  --parent runs/boundary/boundary_contrast_detector_epoch100.pt \
  --folds path/to/folds.json \
  --output runs/bcr_cache

python -m training.train_instance_selector \
  --cache runs/bcr_cache \
  --detector runs/boundary/boundary_contrast_detector_epoch100.pt \
  --seed 17 \
  --output runs/selector_seed17.pt
```

### 3. Single-image inference

Place trained detector and selector checkpoints in `weights/` and run:

```sh
python predict.py path/to/image.jpg --mode combined --device cuda
```

Predictions are printed in original-image pixel coordinates (`[x, y, width, height]`) at the operating confidence threshold of 0.50.

## License notice

This codebase builds on Ultralytics YOLO (`ultralytics==8.3.221`), which is distributed under the GNU Affero General Public License v3.0 (AGPL-3.0). Please comply with Ultralytics' licensing terms when redistributing or deploying derivative works.
