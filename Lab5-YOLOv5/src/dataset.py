from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .metrics import Detection, xywhn_to_xyxy


CLASSES = ["red_block", "blue_block"]


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: int = 4) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (
        ax2 + margin <= bx1
        or bx2 + margin <= ax1
        or ay2 + margin <= by1
        or by2 + margin <= ay1
    )


def read_yolo_label(path: str | Path, image_size: tuple[int, int]) -> list[Detection]:
    width, height = image_size
    labels: list[Detection] = []
    label_path = Path(path)
    if not label_path.exists():
        return labels
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"bad YOLO label line in {path}: {line}")
        cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        labels.append(xywhn_to_xyxy((cls, cx, cy, bw, bh), width, height))
    return labels


def write_yolo_label(path: str | Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cls, cx, cy, bw, bh in boxes)
    Path(path).write_text(text + ("\n" if text else ""), encoding="utf-8")


def generate_synthetic_dataset(root: str | Path, train_count: int = 40, val_count: int = 12, size: int = 160, seed: int = 7) -> None:
    root = Path(root)
    rng = random.Random(seed)
    for split, count in [("train", train_count), ("val", val_count)]:
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            image = Image.new("RGB", (size, size), (245, 245, 245))
            draw = ImageDraw.Draw(image)
            labels: list[tuple[int, float, float, float, float]] = []
            placed: list[tuple[int, int, int, int]] = []
            objects = rng.randint(1, 3)
            for _ in range(objects):
                for _attempt in range(50):
                    cls = rng.randint(0, 1)
                    w = rng.randint(24, 48)
                    h = rng.randint(24, 48)
                    x1 = rng.randint(5, size - w - 5)
                    y1 = rng.randint(5, size - h - 5)
                    x2 = x1 + w
                    y2 = y1 + h
                    box = (x1, y1, x2, y2)
                    if not any(_overlaps(box, old) for old in placed):
                        placed.append(box)
                        break
                else:
                    continue
                color = (220, 40, 40) if cls == 0 else (40, 90, 220)
                draw.rectangle([x1, y1, x2, y2], fill=color)
                labels.append((cls, (x1 + x2) / 2 / size, (y1 + y2) / 2 / size, w / size, h / size))
            image.save(image_dir / f"{idx:04d}.png")
            write_yolo_label(label_dir / f"{idx:04d}.txt", labels)


def list_image_label_pairs(root: str | Path, split: str) -> list[tuple[Path, Path]]:
    root = Path(root)
    images = sorted((root / "images" / split).glob("*.png"))
    return [(p, root / "labels" / split / f"{p.stem}.txt") for p in images]


class SyntheticYoloDataset:
    def __init__(self, root: str | Path, split: str = "train", image_size: int = 160):
        self.pairs = list_image_label_pairs(root, split)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        import torch

        image_path, label_path = self.pairs[idx]
        image = Image.open(image_path).convert("RGB").resize((self.image_size, self.image_size))
        arr = np.asarray(image).astype("float32") / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1)
        labels = read_yolo_label(label_path, (self.image_size, self.image_size))
        target = torch.tensor(
            [[d.cls, *d.box] for d in labels],
            dtype=torch.float32,
        )
        return x, target
