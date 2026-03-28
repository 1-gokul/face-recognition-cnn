"""
Evaluation and inference module.
Generates classification report, confusion matrix, and per-class metrics.
"""

import json
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from src.model   import build_model
from src.dataset import FaceDataset, get_val_transforms, FACE_CASCADE


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(model_path: str, data_dir: str, results_dir: str = "results"):
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = FaceDataset(data_dir, transform=get_val_transforms(), phase="val")
    loader  = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)

    model = build_model(dataset.num_classes, pretrained=True, weights_path=model_path)
    model = model.to(device).eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            logits = model(imgs)
            preds  = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    idx_to_class = dataset.idx_to_class()
    class_names  = [idx_to_class[i] for i in range(dataset.num_classes)]

    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    cm     = confusion_matrix(all_labels, all_preds)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    with open(results_path / "classification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    np.save(results_path / "confusion_matrix.npy", cm)

    overall_acc = report["accuracy"] * 100
    print(f"[✓] Overall Accuracy: {overall_acc:.2f}%")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    return report


# ── Inference ─────────────────────────────────────────────────────────────────

class FaceRecognizer:
    """
    Real-time / single-image face recognizer.
    Detects face → crops → predicts identity + confidence.
    """

    def __init__(self, model_path: str, class_map_path: str, threshold: float = 0.7):
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_val_transforms()
        self.threshold = threshold

        with open(class_map_path) as f:
            self.idx_to_class = {int(k): v for k, v in json.load(f).items()}

        self.model = build_model(len(self.idx_to_class), pretrained=True, weights_path=model_path)
        self.model = self.model.to(self.device).eval()

    def predict_image(self, img_path: str) -> dict:
        img  = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return {"error": "No face detected"}

        x, y, w, h = faces[0]
        face_crop  = img[y:y+h, x:x+w]
        face_pil   = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
        tensor     = self.transform(face_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs  = F.softmax(logits, dim=1)
            conf, pred_idx = probs.max(dim=1)
            conf      = conf.item()
            pred_idx  = pred_idx.item()

        if conf < self.threshold:
            return {"identity": "Unknown", "confidence": conf}

        return {
            "identity":   self.idx_to_class[pred_idx],
            "confidence": round(conf, 4),
            "bbox":       [int(x), int(y), int(w), int(h)],
        }

    def predict_webcam(self):
        cap = cv2.VideoCapture(0)
        print("[✓] Webcam mode started. Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

            for (x, y, w, h) in faces:
                face_crop = frame[y:y+h, x:x+w]
                face_pil  = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
                tensor    = self.transform(face_pil).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    logits = self.model(tensor)
                    probs  = F.softmax(logits, dim=1)
                    conf, pred_idx = probs.max(dim=1)
                    conf, pred_idx = conf.item(), pred_idx.item()

                label = (
                    f"{self.idx_to_class[pred_idx]} ({conf*100:.1f}%)"
                    if conf >= self.threshold else "Unknown"
                )
                color = (0, 255, 0) if conf >= self.threshold else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Face Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",     required=True)
    parser.add_argument("--data_dir",  default="data/processed")
    parser.add_argument("--eval",      action="store_true")
    parser.add_argument("--image",     type=str, help="Path to image for single inference")
    parser.add_argument("--class_map", type=str, default="results/class_map.json")
    parser.add_argument("--webcam",    action="store_true")
    args = parser.parse_args()

    if args.eval:
        evaluate(args.model, args.data_dir)
    elif args.image:
        rec = FaceRecognizer(args.model, args.class_map)
        print(rec.predict_image(args.image))
    elif args.webcam:
        rec = FaceRecognizer(args.model, args.class_map)
        rec.predict_webcam()
