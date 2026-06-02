from __future__ import annotations

import argparse

from src.dataset import generate_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a synthetic custom detection dataset.")
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--train-count", type=int, default=40)
    parser.add_argument("--val-count", type=int, default=12)
    args = parser.parse_args()
    generate_synthetic_dataset(args.out, args.train_count, args.val_count)


if __name__ == "__main__":
    main()

