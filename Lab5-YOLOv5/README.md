# 实验5：基于 YOLOv5 模型的目标检测

## 运行

```bash
cd ex5
export PYTHONPATH="$(pwd)/../.pyuser/lib/python3.10/site-packages"
python3 -m unittest discover -s tests
python3 make_synthetic_data.py --out data/synthetic
python3 evaluate.py --data data/synthetic --split val
python3 detect.py --source data/synthetic/images/val/0000.png
```

安装 PyTorch 后可训练 Tiny-YOLOv5 风格模型：

```bash
export PYTHONPATH="$(pwd)/../.pyuser/lib/python3.10/site-packages"
pip install -r requirements.txt
python3 train.py --data data/synthetic --epochs 20
```

真实自定义数据集应采用 YOLO 格式：`images/train`、`images/val`、`labels/train`、`labels/val`，标签行为 `class cx cy w h`，坐标归一化到 0-1。
