"""Refine each side of a box using inside/outside feature contrast on normal sampling rays."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def training_loss(refined_boxes, coarse_boxes, gt_boxes, positive_mask):
    """Mean per-positive, side-normalized regression with a penalty for worsening a side."""
    if refined_boxes.shape != coarse_boxes.shape or gt_boxes.shape != coarse_boxes.shape:
        raise ValueError("refined, coarse and matched GT boxes must have the same shape")
    if coarse_boxes.ndim != 3 or coarse_boxes.shape[-1] != 4:
        raise ValueError("expected [N,K,4] pixel xyxy boxes")
    if positive_mask.shape != coarse_boxes.shape[:2]:
        raise ValueError("positive_mask must have shape [N,K]")
    coarse = coarse_boxes.detach().float()
    target = gt_boxes.detach().float()
    valid = positive_mask.bool()
    for boxes in (coarse, target):
        valid = valid & boxes.isfinite().all(-1) & (boxes[..., 2:] > boxes[..., :2]).all(-1)
    # Padded GT rows may contain NaN. Mask before subtraction to keep backward finite.
    active = valid.unsqueeze(-1)
    target = torch.where(active, target, 0.0)
    coarse = torch.where(active, coarse, 0.0)
    refined = torch.where(active, refined_boxes.float(), 0.0)
    scale = (target[..., 2:] - target[..., :2]).clamp_min(1.0).repeat(1, 1, 2)
    residual = (refined - target) / scale
    baseline = (coarse - target).abs() / scale
    regression = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none", beta=0.05)
    degradation = (residual.abs() - baseline).clamp_min(0.0)
    return (regression + 0.5 * degradation).mean(-1).sum() / valid.sum().clamp_min(1)


class BoundaryContrastRefiner(nn.Module):
    """channels follows P3, P4, P5 order. stride is P3's stride in input pixels.

    boxes use padded model-input coordinates. A True template_mask entry selects
    the matched descriptor. Without a mask, all supplied templates are used.
    Outputs and geometric calculations are float32, including under autocast.
    """

    training_loss = staticmethod(training_loss)

    def __init__(self, channels, descriptor_dim=16, stride=8):
        super().__init__()
        if len(channels) != 3 or min(channels) < 1 or descriptor_dim < 1 or stride <= 0:
            raise ValueError("expected three positive channel counts, descriptor_dim and P3 stride")
        self.stride = float(stride)
        self.descriptor_dim = descriptor_dim
        self.projections = nn.ModuleList(
            nn.Conv2d(c, descriptor_dim, 1, bias=False) for c in channels
        )
        # A small initial fraction lets the evidence branches receive gradients immediately.
        self.side_gain = nn.Parameter(torch.full((4,), math.atanh(0.10)))
        self.register_buffer(
            "normals", torch.tensor([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        )
        self.register_buffer("tangents", torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9]))
        self.register_buffer("offsets", torch.linspace(-1.0, 1.0, 5))

    def _sample(self, field, points):
        """Sample all rays in one grid. xy=(stride/2,stride/2) is P3 cell (0,0)."""
        n, _, h, w = field.shape
        extent = points.new_tensor([w, h]) * self.stride
        grid = (points * (2.0 / extent) - 1.0).reshape(n, -1, 1, 2)
        vectors = F.grid_sample(
            field, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        vectors = (
            vectors.squeeze(-1).transpose(1, 2).reshape(*points.shape[:-1], self.descriptor_dim)
        )
        return F.normalize(vectors, dim=-1, eps=1e-6)

    def _refine(self, field, boxes, templates, mask):
        extent = boxes.new_tensor([field.shape[-1], field.shape[-2]]) * self.stride
        finite = boxes.isfinite().all(-1, keepdim=True)
        boxes = torch.where(finite, boxes, 0.0)
        low = torch.minimum(boxes[..., :2].clamp_min(0.0), extent)
        high = torch.maximum(low, torch.minimum(boxes[..., 2:].clamp_min(0.0), extent))
        coarse = torch.cat((low, high), -1)
        wh = high - low
        length = torch.cat((wh, wh), -1)
        # Each side can move at most 15% of its dimension or two P3 cells.
        radius = (0.15 * length).clamp_max(2.0 * self.stride)
        band = (0.08 * length).clamp_max(0.5 * self.stride)
        t = self.tangents.float()
        x = low[..., 0:1] + wh[..., 0:1] * t
        y = low[..., 1:2] + wh[..., 1:2] * t
        fixed = coarse.unsqueeze(-1).expand(-1, -1, -1, t.numel())
        ray_x = torch.stack((fixed[:, :, 0], x, fixed[:, :, 2], x), 2)
        ray_y = torch.stack((y, fixed[:, :, 1], y, fixed[:, :, 3]), 2)
        base = torch.stack((ray_x, ray_y), -1).unsqueeze(-2)
        normal = self.normals.float().view(1, 1, 4, 1, 1, 2)
        offsets = self.offsets.float()
        distance = radius.unsqueeze(-1) * offsets
        # Two local, side-specific reference depths on each ray preserve ring appearance.
        depth = torch.stack(
            (
                (0.15 * length).clamp_max(1.25 * self.stride),
                (0.30 * length).clamp_max(2.5 * self.stride),
            ),
            -1,
        )
        distances = torch.cat(
            (distance - band.unsqueeze(-1), distance + band.unsqueeze(-1), -depth), -1
        )
        points = base + normal * distances[:, :, :, None, :, None]
        sampled = self._sample(field, points)
        count = offsets.numel()
        inner, outer, refs = sampled.split((count, count, 2), dim=-2)

        # Compare both members of a pair to the SAME reference. If both match a
        # background or hollow centre, their signed difference contributes no support.
        def similarity_to(ref):
            return (inner * ref).sum(-1) - (outer * ref).sum(-1)

        margin = torch.maximum(similarity_to(refs[..., :1, :]), similarity_to(refs[..., 1:, :]))
        if templates is not None:
            safe = torch.where(mask[..., None], templates.float(), 0.0)
            external = F.normalize(safe, dim=-1, eps=1e-6)[:, :, None, None, None, :]
            margin = torch.where(mask[:, :, None, None, None], similarity_to(external), margin)
        contrast = (1.0 - (inner * outer).sum(-1)).clamp(0.0, 2.0)
        evidence = (margin - 0.03).clamp(0.0, 1.0) * contrast.clamp_min(1e-8).sqrt().clamp_max(1.0)
        in_image = ((points >= 0.0) & (points <= extent)).all(-1)
        valid_pair = in_image[..., :count] & in_image[..., count : 2 * count]
        evidence = torch.where(valid_pair, evidence, 0.0)

        # A ray abstains unless a shift beats the zero-displacement hypothesis.
        centre = count // 2
        evidence = (evidence - evidence[..., centre : centre + 1]).clamp_min(0.0)
        # Across tangents, give reliable
        # outward extrema extra weight, but require a second ray for full confidence.
        votes = evidence.square() * torch.exp(-offsets.abs())
        ray_offset = (votes * offsets).sum(-1) / votes.sum(-1).clamp_min(1e-6)
        strength = evidence.amax(-1)
        weights = strength.square() * torch.exp(2.0 * ray_offset)
        envelope = (weights * ray_offset).sum(-1) / weights.sum(-1).clamp_min(1e-6)
        strongest = strength.topk(2, dim=-1).values
        confidence = 0.25 * strongest[..., 0] + 0.75 * strongest[..., 1]
        signed = self.normals.float().sum(-1)
        delta = signed * radius * envelope * confidence * self.side_gain.float().tanh()
        movable = (coarse > 0.0) & (coarse < extent.repeat(2)) & (wh > 0.0).all(-1, keepdim=True)
        return torch.minimum(
            (coarse + torch.where(movable, delta, 0.0)).clamp_min(0.0), extent.repeat(2)
        )

    def forward(self, features, boxes, templates=None, template_mask=None):
        if boxes.ndim != 3 or boxes.shape[-1] != 4 or not boxes.is_floating_point():
            raise ValueError("boxes must be floating point [N,K,4] in model-input pixels")
        if len(features) != 3 or any(f.ndim != 4 or f.shape[0] != boxes.shape[0] for f in features):
            raise ValueError("features must be three [N,C,H,W] maps in P3/P4/P5 order")
        if templates is not None and templates.shape != (*boxes.shape[:2], self.descriptor_dim):
            raise ValueError("templates must have shape [N,K,descriptor_dim]")
        if template_mask is not None and template_mask.shape != boxes.shape[:2]:
            raise ValueError("template_mask must have shape [N,K]")
        if boxes.numel() == 0:
            return boxes.float() + self.side_gain.float().sum() * 0.0
        field = self.projections[0](features[0])
        for projection, feature in zip(self.projections[1:], features[1:]):
            field = field + F.interpolate(
                projection(feature), size=field.shape[-2:], mode="bilinear", align_corners=False
            )
        if templates is not None:
            valid_template = templates.isfinite().all(-1) & (templates.detach().abs().amax(-1) > 0)
            template_mask = (
                valid_template if template_mask is None else valid_template & template_mask.bool()
            )
        with torch.autocast(device_type=boxes.device.type, enabled=False):
            field = field.float()
            # A single detector view supplies up to 300 independent candidates.
            if not self.training and boxes.shape[0] == 1 and boxes.shape[1] <= 300:
                return self._refine(field, boxes.float(), templates, template_mask)
            outputs = []
            for start in range(0, boxes.shape[1], 32):
                end = start + 32
                outputs.append(
                    self._refine(
                        field,
                        boxes[:, start:end].float(),
                        None if templates is None else templates[:, start:end],
                        None if template_mask is None else template_mask[:, start:end],
                    )
                )
            return torch.cat(outputs, 1)
