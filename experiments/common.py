"""Repository-relative locations for archived inputs and experiment outputs."""
import os
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
if "YOLO_CONFIG_DIR" not in os.environ:
    settings = PACKAGE / "runs/settings/legacy"
    settings.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(settings)
SPLIT = PACKAGE / "dataset"
OUT = Path(os.environ.get("RELEASE_ROD_OUTPUT") or os.environ.get("PULLROD_OUTPUT") or PACKAGE / "runs" / "reproduced").resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PACKAGE))


def model_stem(name):
    """Use the training/checkpoint stem for each displayed method name."""
    return name.lower().replace(" ", "_")
