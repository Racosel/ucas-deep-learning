import tempfile
import unittest
from pathlib import Path

from src.dataset import generate_synthetic_dataset, list_image_label_pairs, read_yolo_label
from src.heuristic_detector import detect_colored_blocks
from src.metrics import Detection, iou_xyxy, precision_recall_f1


class DetectionTest(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_precision_recall_f1(self):
        pred = [[Detection(0, 0.9, (0, 0, 10, 10))]]
        target = [[Detection(0, 1.0, (1, 1, 11, 11))]]
        metrics = precision_recall_f1(pred, target, iou_threshold=0.5)
        self.assertEqual(metrics["tp"], 1)
        self.assertGreater(metrics["f1"], 0.99)

    def test_synthetic_detector_reaches_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            generate_synthetic_dataset(tmp, train_count=3, val_count=5, seed=11)
            pairs = list_image_label_pairs(tmp, "val")
            preds = [detect_colored_blocks(image) for image, _ in pairs]
            targets = [read_yolo_label(label, (160, 160)) for _, label in pairs]
            metrics = precision_recall_f1(preds, targets, iou_threshold=0.5)
            self.assertGreaterEqual(metrics["precision"], 0.9)
            self.assertGreaterEqual(metrics["recall"], 0.9)


if __name__ == "__main__":
    unittest.main()

