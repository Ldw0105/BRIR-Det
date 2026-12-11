"""YOLO11s detector and auxiliary side-regression loss for boundary contrast refinement."""

import torch
from torch.nn import functional as F
from torchvision.ops import box_iou

from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.ops import xywh2xyxy, xyxy2xywh

from .boundary_contrast_refinement import BoundaryContrastRefiner

CANDIDATES = 300
RANKED_POSITIVES = 16
DENSE_POSITIVES = 8


class TrainingMaps(list):
    """Keep the pyramid features for the current forward pass alongside the raw detector maps."""

    def __init__(self, maps, features):
        super().__init__(maps)
        self.features = features


def _take(tensor, indices):
    return tensor.gather(1, indices.unsqueeze(-1).expand(-1, -1, tensor.size(-1)))


def _unpack(decoded):
    boxes = xywh2xyxy(decoded[:, :4].transpose(1, 2).float())
    return boxes, decoded[:, 4].float()


@torch.no_grad()
def _training_indices(boxes, scores, batch):
    """Match actual ranked proposals and supplement them with high-IoU dense detections."""
    n, count = scores.shape
    height, width = batch["img"].shape[-2:]
    labels = batch["bboxes"].to(boxes, non_blocking=True)
    labels = xywh2xyxy(labels * boxes.new_tensor((width, height, width, height)))
    batch_idx = batch["batch_idx"].flatten().to(device=boxes.device)
    ranked = scores.topk(min(CANDIDATES, count), dim=1).indices
    k_ranked = min(RANKED_POSITIVES, ranked.size(1))
    k_dense = min(DENSE_POSITIVES, count)
    k = k_ranked + k_dense
    indices = ranked[:, :1].expand(n, k).clone()
    targets = boxes.new_zeros((n, k, 4))
    positive = torch.zeros_like(indices, dtype=torch.bool)
    for i in range(n):
        gt = labels[batch_idx == i]
        if not len(gt):
            continue
        iou, nearest = box_iou(boxes[i], gt).max(dim=1)
        keep = ranked[i]
        ranked_scores = scores[i, keep].masked_fill(iou[keep] < 0.10, -1)
        values, order = ranked_scores.topk(k_ranked)
        selected = keep[order]
        indices[i, :k_ranked] = selected
        positive[i, :k_ranked] = values >= 0
        # Suppress only sampled positives; low-confidence boxes can be useful early on.
        available = iou.masked_fill(scores[i] < 0, -1)
        available[selected] = torch.where(values >= 0, -1.0, available[selected])
        overlap, extra = available.topk(k_dense)
        indices[i, k_ranked:] = extra
        positive[i, k_ranked:] = overlap > 0
        targets[i] = gt[nearest[indices[i]]]
    return indices, targets, positive


class BoundaryContrastDetectHead(Detect):
    """Refine the top 300 native candidates and preserve their foreground probabilities."""

    def forward(self, features):
        native = super().forward(list(features))
        if self.training:
            return TrainingMaps(native, features)
        decoded, raw = (native, None) if self.export else native
        boxes, scores = _unpack(decoded)
        scores, ids = scores.topk(min(CANDIDATES, scores.size(1)), dim=1)
        refined = self.boundary_contrast_refiner(features, _take(boxes, ids))
        outputs = torch.cat(
            (xyxy2xywh(refined), scores.clamp_min(0).unsqueeze(-1)), dim=-1
        ).transpose(1, 2)
        outputs = F.pad(outputs, (0, CANDIDATES - outputs.size(2))).contiguous()
        return outputs if self.export else (outputs, raw)

    def refinement_loss(self, raw, batch):
        with torch.no_grad():
            pieces = [
                self._inference([level[i : i + 2].detach() for level in raw])
                for i in range(0, raw[0].size(0), 2)
            ]
            boxes, scores = _unpack(torch.cat(pieces, dim=0))
            h, w = batch["img"].shape[-2:]
            boxes = torch.minimum(boxes.clamp_min(0), boxes.new_tensor((w, h, w, h)))
            indices, targets, positive = _training_indices(boxes, scores, batch)
            sampled = _take(boxes, indices)
        refined = self.boundary_contrast_refiner(raw.features, sampled)
        return self.boundary_contrast_refiner.training_loss(refined, sampled, targets, positive)


class BoundaryContrastDetector(DetectionModel):
    def loss(self, batch, preds=None):
        if preds is None:
            preds = self.forward(batch["img"])
        loss, items = super().loss(batch, preds)
        if self.training:
            loc = self.model[-1].refinement_loss(preds, batch).float()
            zero = torch.zeros_like(loc)
            auxiliary = torch.stack((loc, zero, zero))
            loss = loss + auxiliary * batch["img"].size(0)
            items = items + auxiliary.detach()
        return loss, items


def attach_boundary_contrast_refiner(model):
    """Attach the trained architecture to a one-class P3/P4/P5 YOLO11 detector."""
    if isinstance(model, BoundaryContrastDetector):
        return model
    head = model.model[-1]
    if (
        type(model) is not DetectionModel
        or type(head) is not Detect
        or head.nc != 1
        or head.end2end
        or head.xyxy
    ):
        raise ValueError(
            "Expected a one-class YOLO11 DetectionModel with a conventional xywh Detect head"
        )
    strides = tuple(int(s) for s in head.stride.tolist())
    if strides != (8, 16, 32):
        raise ValueError(f"Expected strides (8, 16, 32), got {strides}")
    channels = tuple(branch[0].conv.in_channels for branch in head.cv2)
    with torch.random.fork_rng(devices=[]):
        refiner = BoundaryContrastRefiner(channels, descriptor_dim=16, stride=strides[0])
    head.__class__ = BoundaryContrastDetectHead
    head.boundary_contrast_refiner = refiner.to(next(head.parameters())).train(head.training)
    model.__class__ = BoundaryContrastDetector
    return model
