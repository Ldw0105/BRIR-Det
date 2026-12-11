"""Image-only two-view prediction with a native or refined detector and an optional set selector."""

import cv2
import numpy as np
import torch
from .checkpoints import load_detector, load_selector
from .dual_scale_candidates import CandidatePool, DualScaleCandidates
from .dual_scale_missed_instance_selection import parent_explanation


class ReleaseRodDetector:
    def __init__(self, detector_weights, selector_weights=None, device=None, *, fast_input=False):
        device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        # Match the FP32 reference both for the archived checkpoints and for optional CPU inference.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        model, self.model_id = load_detector(detector_weights, device)
        self.candidates = DualScaleCandidates(model, fast_input=fast_input)
        self.selector = (
            load_selector(selector_weights, self.model_id, device)
            if selector_weights is not None
            else None
        )

    @torch.inference_mode()
    def predict(self, image, image_id=1):
        """Return original-pixel COCO xywh detections above the historical export floor (0.001)."""
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) == 0
        ):
            raise ValueError("Expected a nonempty uint8 OpenCV BGR image with three channels")
        geometry, views = self.candidates.views(image)
        grid = torch.cat([v.grid for v in views])
        scores = torch.cat([v.probability for v in views])
        pool = CandidatePool(grid, scores, geometry)
        if self.selector is not None:
            boxes = torch.cat([v.box for v in views])
            valid = torch.cat([v.valid for v in views])
            retained = torch.as_tensor(pool.retained, dtype=torch.long, device=scores.device)
            context, _ = parent_explanation(boxes, scores, retained)
            features = self.candidates.features(views)
            scores, _ = self.selector.infer(features, scores, boxes, context, valid)
            pool = CandidatePool(grid, scores, geometry)
        return pool.detections(image_id)


def read_image(path):
    from pathlib import Path

    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image {path}")
    return image


# Backward-compatible name for older project scripts.
PullrodDetector = ReleaseRodDetector
