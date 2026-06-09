# Lab3 自动写诗

## 依赖安装

GPU 版：

```powershell
D:\Python\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

CPU 版：

```powershell
D:\Python\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

## 基础命令

环境自检：

```powershell
D:\Python\python.exe src/main.py check-env
```

正式训练：

```powershell
D:\Python\python.exe src/main.py train --epochs 10 --batch-size 64 --device auto
```

续写生成：

```powershell
D:\Python\python.exe src/main.py generate --checkpoint checkpoints/best.pt --start "湖光秋月两相和"
```

藏头诗生成：

```powershell
D:\Python\python.exe src/main.py acrostic --checkpoint checkpoints/best.pt --head "春江花月"
```

## 快速 smoke test

```powershell
D:\Python\python.exe src/main.py train --epochs 1 --batch-size 8 --max-batches 2 --device cpu
D:\Python\python.exe src/main.py generate --checkpoint checkpoints/last.pt --start "湖光秋月两相和"
```

## 说明

- `check-env` 会检查 `numpy`、`torch`、`CUDA`、`tang.npz`，并尝试做一次最小前向传播。
- 训练默认使用 `Embedding + 2层LSTM + Dropout + Linear`。
- 数据预处理会移除样本前后的 `</s>` 填充，再做 next-token 训练。
