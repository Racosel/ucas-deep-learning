from __future__ import annotations

import argparse
from pathlib import Path

from src.heuristic_detector import detect_colored_blocks, draw_detections


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detection on one image.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="runs/detect/result.png")
    args = parser.parse_args()

    detections = detect_colored_blocks(args.source)
    draw_detections(args.source, detections, args.out)
    for det in detections:
        print(f"class={det.cls} score={det.score:.2f} box={det.box}")
    print(f"saved {Path(args.out)}")


if __name__ == "__main__":
    main()

