from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    cls: int
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def precision_recall_f1(
    predictions: list[list[Detection]],
    targets: list[list[Detection]],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    tp = 0
    fp = 0
    fn = 0

    for pred_img, target_img in zip(predictions, targets):
        matched: set[int] = set()
        for pred in sorted(pred_img, key=lambda d: d.score, reverse=True):
            best_idx = -1
            best_iou = 0.0
            for idx, target in enumerate(target_img):
                if idx in matched or pred.cls != target.cls:
                    continue
                overlap = iou_xyxy(pred.box, target.box)
                if overlap > best_iou:
                    best_iou = overlap
                    best_idx = idx
            if best_idx >= 0 and best_iou >= iou_threshold:
                tp += 1
                matched.add(best_idx)
            else:
                fp += 1
        fn += len(target_img) - len(matched)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def xywhn_to_xyxy(label: tuple[int, float, float, float, float], width: int, height: int) -> Detection:
    cls, cx, cy, bw, bh = label
    x1 = (cx - bw / 2) * width
    y1 = (cy - bh / 2) * height
    x2 = (cx + bw / 2) * width
    y2 = (cy + bh / 2) * height
    return Detection(int(cls), 1.0, (x1, y1, x2, y2))

