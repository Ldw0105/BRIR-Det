"""Portable checkpoints store architecture metadata and tensors, independent of previous Python class paths."""

import hashlib
import os
from pathlib import Path
import tempfile

import torch
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from .detector_integration import BoundaryContrastDetector, attach_boundary_contrast_refiner
from .dual_scale_missed_instance_selection import DualScaleMissedInstanceSelector


def save_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as tmp:
        temporary = Path(tmp.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}|{array.shape}|{array.dtype}\n".encode("utf8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_detector(path, model, epoch):
    state = {k: t.detach().cpu() for k, t in model.state_dict().items()}
    architecture = {k: v for k, v in model.yaml.items() if k != "yaml_file"}
    kind = "boundary_contrast" if isinstance(model, BoundaryContrastDetector) else "native"
    identity = fingerprint(state)
    save_atomic(
        path,
        dict(
            format_version=1,
            kind=kind,
            epoch=epoch,
            architecture=architecture,
            names=dict(model.names),
            state=state,
            model_id=identity,
        ),
    )
    return identity


def load_detector(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format_version"] != 1 or data["kind"] not in {"boundary_contrast", "native"}:
        raise ValueError("Unsupported detector checkpoint")
    expected = "8.3.221"
    if ultralytics.__version__ != expected:
        raise RuntimeError(f"This detector uses Ultralytics {expected}.")
    if fingerprint(data["state"]) != data["model_id"]:
        raise ValueError("Detector weights do not match their stored fingerprint")
    model = DetectionModel(data["architecture"], ch=3, nc=1, verbose=False)
    if data["kind"] == "boundary_contrast":
        model = attach_boundary_contrast_refiner(model)
    model.load_state_dict(data["state"], strict=True)
    model.names = {0: "release_rod_handle"}
    model.args = get_cfg(overrides={"box": 7.5, "cls": 0.5, "dfl": 1.5})
    return model.float().to(device).eval().requires_grad_(False), data["model_id"]


def save_selector(path, head, detector_id, seed, epochs):
    state = {k: t.detach().cpu() for k, t in head.state_dict().items()}
    save_atomic(
        path,
        dict(
            format_version=1,
            kind="dual_scale_missed_instance_selection",
            parent_detector=detector_id,
            seed=seed,
            epochs=epochs,
            state=state,
            model_id=fingerprint(state),
        ),
    )


def load_selector(path, detector_id, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        data.get("kind") != "dual_scale_missed_instance_selection"
        or data.get("format_version") != 1
    ):
        raise ValueError("Expected a dual-scale missed-instance selector checkpoint")
    if data["parent_detector"] != detector_id:
        raise ValueError("This selector was fitted on a different detector")
    if fingerprint(data["state"]) != data["model_id"]:
        raise ValueError("Selector weights do not match their stored fingerprint")
    head = DualScaleMissedInstanceSelector()
    head.load_state_dict(data["state"], strict=True)
    return head.to(device).eval().requires_grad_(False)
