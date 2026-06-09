from __future__ import annotations

import argparse

from src.dataset import generate_synthetic_dataset, list_image_label_pairs, read_yolo_label
from src.heuristic_detector import detect_colored_blocks
from src.metrics import precision_recall_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate detection precision/recall/F1.")
    parser.add_argument("--data", default="data/synthetic")
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    pairs = list_image_label_pairs(args.data, args.split)
    if not pairs:
        generate_synthetic_dataset(args.data)
        pairs = list_image_label_pairs(args.data, args.split)

    predictions = []
    targets = []
    for image_path, label_path in pairs:
        predictions.append(detect_colored_blocks(image_path))
        targets.append(read_yolo_label(label_path, (160, 160)))
    metrics = precision_recall_f1(predictions, targets)
    print(
        "precision={precision:.3f} recall={recall:.3f} f1={f1:.3f} tp={tp} fp={fp} fn={fn}".format(
            **metrics
        )
    )


if __name__ == "__main__":
    main()

