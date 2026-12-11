"""Learn the presence, representative box and localization quality of an unaccounted-for handle."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou
from .dual_scale_candidates import FEATURE_WIDTH

HIDDEN_WIDTH = 48
SELECTION_STEPS = 2
POINTER_EXPONENT = 4


def shifted(p, offset):
    if offset == 0:
        return p
    return torch.sigmoid(torch.logit(p.clamp(1.0e-10, 1 - 1.0e-7)) - offset)


def parent_explanation(box, prob, retained, gt=None):
    """Retained indexes are post-NMS; one-to-one GT assignment is only used to build training labels."""
    active = retained[prob[retained] >= 0.5]
    context = box.new_zeros((len(box), 2))
    if len(active):
        overlap = box_iou(box, box[active]).nan_to_num()
        context = torch.stack([overlap.amax(1), (overlap * prob[active]).amax(1)], 1)
    if gt is None:
        return context, None
    present = torch.zeros(len(gt), device=box.device, dtype=torch.bool)
    if len(gt) and len(active):
        raw = box_iou(box[active], gt).nan_to_num().cpu().numpy()
        import numpy as np

        covered = np.zeros(len(gt), bool)
        for vec in raw:
            candidate = np.where(covered, -1, vec)
            j = int(np.argmax(candidate))
            if candidate[j] >= 0.5:
                covered[j] = True
        present = torch.as_tensor(covered, device=box.device)
    return context, present


def overlap_with_one(box, previous):
    lt = torch.maximum(box[:, :, :2], previous[:, None, :2])
    rb = torch.minimum(box[:, :, 2:], previous[:, None, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area = (box[:, :, 2:] - box[:, :, :2]).clamp_min(0).prod(-1)
    prevarea = (previous[:, 2:] - previous[:, :2]).clamp_min(0).prod(-1)
    return inter / (area + prevarea[:, None] - inter).clamp_min(1.0e-12)


class DualScaleMissedInstanceSelector(nn.Module):
    """Select one representative per recoverable missed instance from the two-view pool."""

    def __init__(self):
        super().__init__()
        h = HIDDEN_WIDTH
        self.register_buffer("center", torch.zeros(FEATURE_WIDTH))
        self.register_buffer("scale", torch.ones(FEATURE_WIDTH))
        self.encoder = nn.Sequential(
            nn.Linear(FEATURE_WIDTH + 4, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU()
        )
        self.state = nn.Linear(2, h, bias=False)
        self.pointer = nn.Linear(h, 1)
        self.quality = nn.Linear(h, 1)
        self.presence = nn.Sequential(nn.Linear(2 * h + 1, h), nn.SiLU(), nn.Linear(h, 1))

    def encode(self, x, p, context):
        norm = ((x - self.center) / self.scale).clamp(-15, 15)
        return self.encoder(
            torch.cat(
                [norm, p[..., None], p.clamp(1.0e-8, 1 - 1.0e-7).logit()[..., None] / 10, context],
                -1,
            )
        )

    def step(self, encoded, previous, stage, valid):
        state = torch.stack([previous, torch.full_like(previous, float(stage))], -1)
        h = F.silu(encoded + self.state(state))
        loc = self.pointer(h).squeeze(-1).masked_fill(~valid, -1.0e4)
        weight = loc.softmax(-1)
        pooled = (weight.unsqueeze(-1) * h).sum(1)
        peak = h.masked_fill(~valid.unsqueeze(-1), -1.0e4).amax(1)
        exist = self.presence(torch.cat([pooled, peak, loc.amax(1, keepdim=True)], 1)).squeeze(-1)
        return loc, weight, exist, self.quality(h).squeeze(-1)

    def loss(self, x, p, boxes, context, valid, iou, remaining):
        h = self.encode(x, p, context)
        n = len(p)
        idx = torch.arange(n, device=p.device)
        previous = torch.zeros_like(p)
        used = torch.zeros_like(valid)
        loss = p.new_zeros(())
        for stage in range(SELECTION_STEPS):
            loc, w, exist, quality = self.step(h, previous, stage, valid & ~used)
            usable = iou.masked_fill(~remaining[:, None, :], 0)
            v, owner = usable.max(-1)
            t = torch.arange(50, 100, 5, device=p.device) / 100.0
            q = (v[..., None] >= t).float().mean(-1) * valid
            q = q.masked_fill(used, 0)
            target = q.amax(1) > 0
            loss = loss + F.binary_cross_entropy_with_logits(exist, target.float())
            # Once existence is conditioned on, all representatives of the same object share pointer mass.
            logw = F.log_softmax(loc, 1)
            logq = q.clamp_min(1.0e-8).log() * POINTER_EXPONENT
            utility = torch.logsumexp(logw + logq, dim=1)
            boxloss = (
                F.binary_cross_entropy_with_logits(quality, q, reduction="none") * w.detach()
            ).sum(1)
            loss = loss + ((-utility + boxloss) * target).sum() / target.sum().clamp_min(1)
            teacher = (logw.detach() + logq).masked_fill(q == 0, -1.0e6).argmax(1)
            selected = target.nonzero().flatten()
            if len(selected):
                remaining = remaining.clone()
                remaining[selected, owner[selected, teacher[selected]]] = False
            overlap = overlap_with_one(boxes, boxes[idx, teacher])
            previous = torch.maximum(previous, overlap * target[:, None])
            used = used.clone()
            used[selected, teacher[selected]] = True
        return loss / SELECTION_STEPS

    def infer(self, x, p, boxes, context, valid):
        assert x.ndim == 2
        encoded = self.encode(x[None], p[None], context[None])
        previous = torch.zeros_like(p)[None]
        used = ~valid.clone()
        result = p.clone()
        survival = p.new_ones(())
        detail = []
        for stage in range(SELECTION_STEPS):
            loc, w, exist, quality = self.step(encoded, previous, stage, ~used[None])
            j = int(loc[0].argmax())
            survival = survival * exist[0].sigmoid()
            r = survival * quality[0, j].sigmoid()
            result[j] = p[j] + (1 - p[j]) * r
            detail.append(
                dict(
                    candidate=j,
                    continue_probability=float(exist[0].sigmoid()),
                    quality=float(quality[0, j].sigmoid()),
                    score=float(result[j]),
                )
            )
            previous = torch.maximum(previous, overlap_with_one(boxes[None], boxes[j : j + 1]))
            used[j] = True
        return result, detail
