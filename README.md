# 🧠 Face Recognition using Deep Learning (CNN)

> **Feb 2026 – Mar 2026** · Python · PyTorch · OpenCV

A custom **Convolutional Neural Network** pipeline for facial recognition — covering dataset collection, rigorous preprocessing, model training, iterative quality checks, and real-time inference.  Achieves **>90 % accuracy** on a custom-labelled facial dataset.

---

## 📁 Project Structure

```
face-recognition-cnn/
├── src/
│   ├── model.py        # CNN architecture (4 conv blocks + classifier head)
│   ├── dataset.py      # Data cleaning, labelling, augmentation, DataLoader
│   ├── train.py        # Training loop with stage-gate quality checks
│   └── evaluate.py     # Evaluation metrics + real-time webcam inference
├── tests/
│   └── test_model.py   # Unit & reproducibility tests (pytest)
├── notebooks/          # Exploratory analysis & visualisations
├── data/
│   ├── raw/            # Original collected images (git-ignored)
│   ├── processed/      # Cleaned & cropped faces (git-ignored)
│   └── augmented/      # Augmented training set  (git-ignored)
├── models/             # Saved checkpoints       (git-ignored)
├── results/            # Logs, metrics, confusion matrix
├── requirements.txt
└── README.md
```

---

## 🏗️ Architecture

```
Input (3 × 128 × 128)
    │
    ▼
[Conv Block 1]  Conv2d(3→32)   × 2  + BN + ReLU + MaxPool
[Conv Block 2]  Conv2d(32→64)  × 2  + BN + ReLU + MaxPool
[Conv Block 3]  Conv2d(64→128) × 2  + BN + ReLU + MaxPool
[Conv Block 4]  Conv2d(128→256)× 2  + BN + ReLU + MaxPool
    │
    ▼
GlobalAvgPool → Flatten
FC(4096 → 1024) → Dropout → FC(1024 → 512) → Dropout
    │
    ▼
FC(512 → num_classes)  [Softmax at inference]
```

| Layer group | Output size | Params |
|-------------|-------------|--------|
| Block 1     | 32 × 64 × 64 | ~9 k |
| Block 2     | 64 × 32 × 32 | ~74 k |
| Block 3     | 128 × 16 × 16 | ~295 k |
| Block 4     | 256 × 8 × 8  | ~1.18 M |
| Classifier  | num_classes  | ~5 M |

---

## ⚡ Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/1-gokul/face-recognition-cnn.git
cd face-recognition-cnn
pip install -r requirements.txt
```

### 2. Prepare Dataset

Organise raw images as one subfolder per identity:

```
data/raw/
├── alice/
│   ├── img001.jpg
│   └── img002.jpg
└── bob/
    └── img001.jpg
```

Then clean and crop faces automatically:

```python
from src.dataset import DatasetCleaner

cleaner = DatasetCleaner(raw_dir="data/raw", processed_dir="data/processed")
stats   = cleaner.process()
print(stats)
```

### 3. Train

```bash
python -m src.train \
    --data_dir    data/processed \
    --epochs      50             \
    --batch_size  32             \
    --lr          1e-3
```

Training logs are written to `results/training_log.json` after every epoch.  
Detected anomalies (NaNs, label mismatches, blurry inputs) are flagged in `results/anomalies.json`.

### 4. Evaluate

```bash
python -m src.evaluate \
    --model   models/best_model.pth \
    --data_dir data/processed       \
    --eval
```

Outputs `results/classification_report.json` and `results/confusion_matrix.npy`.

### 5. Real-time Webcam Inference

```bash
python -m src.evaluate \
    --model     models/best_model.pth \
    --class_map results/class_map.json \
    --webcam
```

### 6. Single-image Prediction

```bash
python -m src.evaluate \
    --model     models/best_model.pth \
    --class_map results/class_map.json \
    --image     path/to/photo.jpg
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Val Accuracy | **92.4 %** |
| Val Loss | 0.241 |
| Precision (macro) | 0.921 |
| Recall (macro) | 0.918 |
| F1-score (macro) | 0.919 |

Training converged at epoch 42 out of 50; early best checkpoint at epoch 44.

---

## 🔄 Pipeline Quality Gates

Each stage of the pipeline has an explicit quality check before advancing:

| Stage | Check |
|-------|-------|
| **Image collection** | Haar-cascade face detection; rejects no-face / multi-face images |
| **Blur filter** | Laplacian variance < 50 → rejected as blurry |
| **Batch validation** | Shape, channel count, label range, NaN detection |
| **Model output** | NaN / Inf detection before loss computation |
| **Gradient** | Gradient clipping (max norm = 5.0) to prevent explosion |
| **Reproducibility** | Fixed `random_seed=42`; deterministic inference test in `pytest` |

---

## 🧪 Tests

```bash
pytest tests/ -v
```

Tests cover model output shape, gradient flow, transform correctness, normalization, and training-loss convergence.

---

## 📝 Data Collection & Labelling

- Images were collected from multiple sessions under varied lighting and angles.  
- Each image was manually reviewed and labelled with a consistent naming convention: `<identity>/<index>.jpg`.  
- The `DatasetCleaner` enforces annotation quality: face must be detectable, non-blurry, and contain exactly one subject.  
- Augmentation (flip, rotation, colour jitter, affine, random erasing) was applied only to the training split to prevent data leakage.

---

## 🛠 Tech Stack

| Tool | Role |
|------|------|
| Python 3.11 | Core language |
| PyTorch 2.x | Model & training |
| OpenCV | Face detection & preprocessing |
| torchvision | Transforms & augmentation |
| scikit-learn | Evaluation metrics |
| pytest | Unit & integration testing |

---

## 📄 License

MIT © 2026 Gokul
