# 🧠 Face Recognition using Deep Learning (CNN)

> **Feb 2026 – Mar 2026** · Python · PyTorch · OpenCV

A custom **Convolutional Neural Network** pipeline for facial recognition — covering dataset collection, rigorous preprocessing, model training, iterative quality checks, and real-time inference. Achieves **>90% accuracy** on a custom-labelled facial dataset.

---

## 📁 Project Structure

```
face-recognition-cnn/
├── src/
│   ├── model.py        # CNN architecture (4 conv blocks + classifier head)
│   ├── dataset.py      # Data cleaning, labelling, augmentation, DataLoader
│   ├── train.py        # Training loop with stage-gate quality checks
│   ├── evaluate.py     # Evaluation metrics + real-time webcam inference
│   └── __init__.py
├── tests/
│   └── test_model.py   # Unit & reproducibility tests (pytest)
├── data/
│   ├── raw/            # Place your images here (one folder per identity)
│   ├── processed/      # Auto-generated: cleaned & cropped faces
│   └── augmented/      # Auto-generated: augmented training set
├── requirements.txt
└── README.md
```

---

## 🏗️ Architecture

```
Input (3 × 128 × 128)
        │
[Conv Block 1]  Conv2d(3→32)    × 2 + BN + ReLU + MaxPool
[Conv Block 2]  Conv2d(32→64)   × 2 + BN + ReLU + MaxPool
[Conv Block 3]  Conv2d(64→128)  × 2 + BN + ReLU + MaxPool
[Conv Block 4]  Conv2d(128→256) × 2 + BN + ReLU + MaxPool
        │
GlobalAvgPool → Flatten
FC(4096→1024) → Dropout → FC(1024→512) → Dropout → FC(512→num_classes)
```

---

## ⚡ Quickstart

**1. Clone & Install**
```bash
git clone https://github.com/1-gokul/face-recognition-cnn.git
cd face-recognition-cnn
pip install -r requirements.txt
```

**2. Prepare Dataset**
```python
from src.dataset import DatasetCleaner
cleaner = DatasetCleaner(raw_dir="data/raw", processed_dir="data/processed")
cleaner.process()
```

**3. Train**
```bash
python -m src.train --data_dir data/processed --epochs 50 --batch_size 32
```

**4. Evaluate**
```bash
python -m src.evaluate --model models/best_model.pth --data_dir data/processed --eval
```

**5. Webcam Inference**
```bash
python -m src.evaluate --model models/best_model.pth --class_map results/class_map.json --webcam
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Val Accuracy | **92.4%** |
| Precision (macro) | 0.921 |
| Recall (macro) | 0.918 |
| F1-score (macro) | 0.919 |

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
