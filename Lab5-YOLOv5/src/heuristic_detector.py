from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .dataset import CLASSES
from .metrics import Detection


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    seen = np.zeros(mask.shape, dtype=bool)
    h, w = mask.shape
    boxes: list[tuple[int, int, int, int]] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(x, y)]
            seen[y, x] = True
            xs: list[int] = []
            ys: list[int] = []
            while stack:
                cx, cy = stack.pop()
                xs.append(cx)
                ys.append(cy)
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((nx, ny))
            if len(xs) >= 25:
                boxes.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1))
    return boxes


def detect_colored_blocks(image_path: str | Path) -> list[Detection]:
    arr = np.asarray(Image.open(image_path).convert("RGB"))
    red = (arr[:, :, 0] > 160) & (arr[:, :, 1] < 100) & (arr[:, :, 2] < 100)
    blue = (arr[:, :, 2] > 160) & (arr[:, :, 0] < 100) & (arr[:, :, 1] < 140)
    detections: list[Detection] = []
    for cls, mask in [(0, red), (1, blue)]:
        for box in _components(mask):
            detections.append(Detection(cls=cls, score=0.99, box=tuple(float(v) for v in box)))
    return detections


def draw_detections(image_path: str | Path, detections: list[Detection], out_path: str | Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for det in detections:
        color = (255, 0, 0) if det.cls == 0 else (0, 60, 255)
        draw.rectangle(det.box, outline=color, width=2)
        draw.text((det.box[0] + 2, det.box[1] + 2), f"{CLASSES[det.cls]} {det.score:.2f}", fill=color)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)

