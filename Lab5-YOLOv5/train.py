from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.dataset import SyntheticYoloDataset, generate_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny YOLOv5-style detector.")
    parser.add_argument("--data", default="data/synthetic")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="runs/tiny_yolov5.pt")
    args = parser.parse_args()

    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from src.model import TinyYOLOv5

    if not Path(args.data, "images", "train").exists():
        generate_synthetic_dataset(args.data)

    dataset = SyntheticYoloDataset(args.data, "train")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=lambda batch: tuple(zip(*batch)))
    model = TinyYOLOv5(num_classes=2).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    l1 = nn.SmoothL1Loss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        steps = 0
        for images, targets in loader:
            x = torch.stack(images).to(args.device)
            pred = model(x)
            loss = simple_yolo_loss(pred, targets, bce, ce, l1, args.device, image_size=dataset.image_size)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
        print(f"epoch={epoch} loss={total / max(steps, 1):.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    Path(out.with_suffix(".yaml")).write_text(yaml.safe_dump({"classes": ["red_block", "blue_block"]}), encoding="utf-8")


def simple_yolo_loss(pred, targets, bce, ce, l1, device, image_size: int):
    import torch

    bs, anchors, gh, gw, dims = pred.shape
    obj_target = torch.zeros((bs, anchors, gh, gw), device=device)
    box_loss = torch.tensor(0.0, device=device)
    cls_loss = torch.tensor(0.0, device=device)
    pos = 0
    for b, boxes in enumerate(targets):
        for box in boxes.to(device):
            cls = box[0].long()
            x1, y1, x2, y2 = box[1:] / image_size
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            bw = x2 - x1
            bh = y2 - y1
            gx = min(int(cx * gw), gw - 1)
            gy = min(int(cy * gh), gh - 1)
            anchor = 0
            obj_target[b, anchor, gy, gx] = 1.0
            raw = pred[b, anchor, gy, gx]
            box_pred = raw[:4].sigmoid()
            box_loss = box_loss + l1(box_pred, torch.stack([cx, cy, bw, bh]))
            cls_loss = cls_loss + ce(raw[5:].unsqueeze(0), cls.unsqueeze(0))
            pos += 1
    obj_loss = bce(pred[..., 4], obj_target)
    return obj_loss + (box_loss + cls_loss) / max(pos, 1)


if __name__ == "__main__":
    main()
