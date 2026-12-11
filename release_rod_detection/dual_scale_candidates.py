"""Build paired 1280/640 candidate views and the 40 features used by the instance selector."""

from dataclasses import dataclass
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import box_iou, nms
from ultralytics.utils.ops import xywh2xyxy

NATIVE_SIZE = 1280
HALF_SIZE = 640
PADDING = 114
VIEW_CANDIDATES = 300
EXPORT_FLOOR = 0.001
NMS_IOU = 0.60
OPERATING_CONFIDENCE = 0.50
POWERS = (1, 4, 12)
OWN_WIDTH = 19
FEATURE_WIDTH = OWN_WIDTH + 3 * (1 + len(POWERS)) + 3 * len(POWERS)


def square(image, size=NATIVE_SIZE, *, fast_input=False):
    height, width = image.shape[:2]
    side = max(height, width)
    ox, oy = (side - width) // 2, (side - height) // 2
    if fast_input:
        canvas = image if width == height else cv2.copyMakeBorder(
            image, oy, side - height - oy, ox, side - width - ox,
            cv2.BORDER_CONSTANT | cv2.BORDER_ISOLATED, value=(PADDING,) * 3,
        )
    else:
        canvas = np.full((side, side, 3), PADDING, dtype=np.uint8)
        canvas[oy : oy + height, ox : ox + width] = image
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR), (
        width,
        height,
        side,
        ox,
        oy,
    )


def image_tensor(image, device, *, fast_input=False):
    if fast_input:
        bgr = torch.from_numpy(np.ascontiguousarray(image)).to(device)
        rgb = bgr.permute(2, 0, 1).flip((0,)).contiguous()
        return rgb[None].float() / 255
    rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb).to(device)[None].float() / 255


class CandidatePool:
    """Historical score floor, NMS in input coordinates, then clipping in original image pixels."""

    def __init__(self, grid, probabilities, geometry):
        self.grid = grid.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        self.scores = (
            probabilities.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        )
        w, h, side, ox, oy = geometry
        self.xyxy = self.grid.astype(np.float64) * side / NATIVE_SIZE - [ox, oy, ox, oy]
        self.xyxy[:, [0, 2]] = self.xyxy[:, [0, 2]].clip(0, w)
        self.xyxy[:, [1, 3]] = self.xyxy[:, [1, 3]].clip(0, h)
        valid = (self.xyxy[:, 2:] > self.xyxy[:, :2]).all(axis=1)
        ids = np.flatnonzero(self.scores > EXPORT_FLOOR)
        if len(ids):
            keep = nms(
                torch.from_numpy(self.grid[ids]), torch.from_numpy(self.scores[ids]), NMS_IOU
            )
            ids = ids[keep.numpy()[:VIEW_CANDIDATES]]
        self.retained = ids[valid[ids]]

    def detections(self, image_id):
        result = []
        for idx in self.retained:
            x1, y1, x2, y2 = self.xyxy[idx]
            result.append(
                dict(
                    image_id=image_id,
                    category_id=1,
                    score=float(self.scores[idx]),
                    bbox=[x1, y1, x2 - x1, y2 - y1],
                )
            )
        return result


@dataclass
class View:
    grid: torch.Tensor
    box: torch.Tensor
    probability: torch.Tensor
    level: torch.Tensor
    appearance_free: torch.Tensor
    valid: torch.Tensor


def neg_log_rank(scores):
    """Ties get their midrank. Ranking is over valid entries only."""
    if not scores.numel():
        return scores.clone()
    ordered = scores.sort().values
    left = torch.searchsorted(ordered, scores.contiguous())
    right = torch.searchsorted(ordered, scores.contiguous(), right=True)
    upper_fraction = 1 - (left + right).to(torch.float64) / (2 * len(scores))
    return -upper_fraction.log().to(scores.dtype)


@torch.inference_mode()
def observe(det, image, geom, multiple=1.0, offset=0.0):
    prediction, raw = det.model(image_tensor(image, det.device, fast_input=det.fast_input))
    head = det.model.model[-1]
    logits = torch.cat([v.flatten(2) for v in raw], 2)[0]
    p = logits[-1].sigmoid()
    selected = p.topk(det.k).indices
    decoded = prediction[0]
    if decoded.shape[1] > det.k:
        decoded = decoded[:, selected]
    assert torch.equal(decoded[4], p[selected]) and len(selected) == det.k
    grid = (xywh2xyxy(decoded[:4].T).contiguous() - offset) * multiple
    width, height, side, ox, oy = geom
    original = grid * (side / det.size) - grid.new_tensor([ox, oy, ox, oy])
    unit = (original / grid.new_tensor([width, height, width, height])).clamp(0, 1)
    wh = unit[:, 2:] - unit[:, :2]
    valid = (wh > 0).all(1)
    lengths = [v.shape[-1] * v.shape[-2] for v in raw]
    level = torch.bucketize(selected, selected.new_tensor(np.cumsum(lengths)[:-1]), right=True)
    dist = logits[:-1, selected].T.reshape(-1, 4, head.reg_max).softmax(-1)
    bins = torch.arange(head.reg_max, device=p.device, dtype=p.dtype)
    mean = (dist * bins).sum(-1, keepdim=True)
    deviation = ((dist * (bins - mean).square()).sum(-1) + 1.0e-8).sqrt()
    entropy = -(dist * dist.clamp_min(1.0e-14).log()).sum(-1)
    peak = dist.amax(-1)
    probability = p[selected]
    global_rank = torch.zeros_like(probability)
    global_rank[valid] = neg_log_rank(probability[valid])
    level_rank = torch.zeros_like(probability)
    for scale in range(3):
        mask = valid & (level == scale)
        level_rank[mask] = neg_log_rank(probability[mask])
    own = torch.cat(
        [
            F.one_hot(level, 3).float(),
            global_rank[:, None],
            level_rank[:, None],
            wh.clamp_min(1.0e-5).log(),
            peak,
            entropy,
            deviation,
        ],
        1,
    )
    assert own.shape == (det.k, OWN_WIDTH) and torch.isfinite(own).all()
    return View(grid, unit, probability, level, own, valid)


def association(kernel, weights):
    """Centered linear statistic divided by the SD of a uniform finite permutation of the ranks."""
    centered = kernel - kernel.mean(-1, keepdim=True)
    weights = weights - weights.mean()
    variance = centered.square().sum(-1) * weights.square().sum() / max(1, len(weights) - 1)
    covariance = (centered * weights).sum(-1)
    return torch.where(variance > 1.0e-12, covariance / variance.clamp_min(1.0e-12).sqrt(), 0.0)


def cross_features(query, support):
    """Geometry and standardized association of within-level score rank with cross-view overlap."""
    iou = box_iou(query.box, support.box).nan_to_num()
    geometry, ranks = [], []
    for level in range(3):
        take = support.valid & (support.level == level)
        matrix = iou[:, take]
        if matrix.shape[1] == 0:
            geometry.append(iou.new_zeros((len(iou), len(POWERS) + 1)))
            ranks.append(iou.new_zeros((len(iou), len(POWERS))))
            continue
        kernels = torch.stack([matrix.pow(k) for k in POWERS], 1)
        weights = support.appearance_free[take, 4]
        geometry.append(torch.cat((matrix.amax(1, keepdim=True), kernels.mean(-1)), 1))
        ranks.append(association(kernels, weights))
    return torch.cat([query.appearance_free, *geometry, *ranks], 1)


class DualScaleCandidates:
    def __init__(self, model, *, fast_input=False):
        self.model = model
        self.device = next(model.parameters()).device
        self.fast_input = fast_input and self.device.type == "cuda"
        self.k = VIEW_CANDIDATES
        self.size = NATIVE_SIZE

    @torch.inference_mode()
    def views(self, image):
        full, geom = square(image, self.size, fast_input=self.fast_input)
        margin = (self.size - HALF_SIZE) // 2
        half = np.full_like(full, PADDING)
        half[margin : margin + HALF_SIZE, margin : margin + HALF_SIZE] = cv2.resize(
            full, (HALF_SIZE, HALF_SIZE), interpolation=cv2.INTER_AREA
        )
        return geom, (
            observe(self, full, geom),
            observe(self, half, geom, self.size / HALF_SIZE, margin),
        )

    @staticmethod
    def features(views):
        a, b = views
        return torch.cat((cross_features(a, b), cross_features(b, a)))
