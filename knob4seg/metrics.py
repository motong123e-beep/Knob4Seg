"""gIoU / cIoU under the official multi-target protocol.

gIoU: global intersection over global union, accumulated over the whole split.
cIoU: mean per-sample IoU.

For multi-target samples the prediction and ground truth are matched greedily by
IoU before accumulation; unmatched predictions contribute their area to the
union (no credit), missing targets contribute no intersection.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0


def _match(preds: list[np.ndarray], gts: list[np.ndarray]) -> list[tuple[int, int]]:
    """Greedy IoU matching, highest pair first."""
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            pairs.append((_iou(p, g), i, j))
    pairs.sort(reverse=True)
    used_p, used_g, out = set(), set(), []
    for _, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j))
    return out


class SegmentationMeter:
    def __init__(self) -> None:
        self.inter = 0.0
        self.union = 0.0
        self.iou_sum = 0.0
        self.count = 0

    def add(self, preds: Iterable[np.ndarray], gts: Iterable[np.ndarray]) -> None:
        preds, gts = list(preds), list(gts)
        pairs = _match(preds, gts)
        sample_inter = sum(np.logical_and(preds[i], gts[j]).sum() for i, j in pairs)
        pred_area = sum(p.sum() for p in preds)
        gt_area = sum(g.sum() for g in gts)
        matched_inter = sample_inter
        sample_union = pred_area + gt_area - matched_inter
        self.inter += sample_inter
        self.union += sample_union
        self.iou_sum += float(sample_inter / sample_union) if sample_union else 1.0
        self.count += 1

    def result(self) -> dict:
        return {
            "gIoU": self.inter / self.union if self.union else 0.0,
            "cIoU": self.iou_sum / self.count if self.count else 0.0,
            "count": self.count,
        }
