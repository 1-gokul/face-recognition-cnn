"""
Unit tests for model, dataset pipeline, and preprocessing.
Iterative quality checks to ensure reliable and reproducible outcomes.
"""

import pytest
import torch
import numpy as np
from PIL import Image

from src.model   import FaceRecognitionCNN, build_model
from src.dataset import get_train_transforms, get_val_transforms, DatasetCleaner


# ── Model Tests ───────────────────────────────────────────────────────────────

class TestFaceRecognitionCNN:

    def setup_method(self):
        self.num_classes = 10
        self.model = FaceRecognitionCNN(num_classes=self.num_classes)
        self.model.eval()

    def test_output_shape(self):
        x = torch.randn(4, 3, 128, 128)
        with torch.no_grad():
            out = self.model(x)
        assert out.shape == (4, self.num_classes), \
            f"Expected (4, {self.num_classes}), got {out.shape}"

    def test_no_nan_in_output(self):
        x = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            out = self.model(x)
        assert not torch.isnan(out).any(), "NaN in model output"

    def test_embedding_shape(self):
        x = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            emb = self.model.get_embedding(x)
        assert emb.shape == (2, 512), f"Expected (2, 512), got {emb.shape}"

    def test_build_model_factory(self):
        model = build_model(num_classes=5)
        assert isinstance(model, FaceRecognitionCNN)

    def test_gradient_flow(self):
        self.model.train()
        x      = torch.randn(2, 3, 128, 128, requires_grad=False)
        labels = torch.randint(0, self.num_classes, (2,))
        loss   = torch.nn.CrossEntropyLoss()(self.model(x), labels)
        loss.backward()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_different_class_counts(self):
        for n in [2, 5, 50, 200]:
            m = FaceRecognitionCNN(num_classes=n)
            x = torch.randn(1, 3, 128, 128)
            assert m(x).shape == (1, n)


# ── Transform Tests ───────────────────────────────────────────────────────────

class TestTransforms:

    def _dummy_pil(self):
        arr = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
        return Image.fromarray(arr)

    def test_train_transform_output_shape(self):
        img    = self._dummy_pil()
        tensor = get_train_transforms()(img)
        assert tensor.shape == (3, 128, 128)

    def test_val_transform_output_shape(self):
        img    = self._dummy_pil()
        tensor = get_val_transforms()(img)
        assert tensor.shape == (3, 128, 128)

    def test_train_transform_produces_floats(self):
        img    = self._dummy_pil()
        tensor = get_train_transforms()(img)
        assert tensor.dtype == torch.float32

    def test_normalization_range(self):
        # After normalization, pixel values should not be in [0, 1] raw range
        img    = self._dummy_pil()
        tensor = get_val_transforms()(img)
        assert tensor.min() < 0 or tensor.max() > 1, \
            "Normalization should shift values outside [0,1]"


# ── Reproducibility Tests ─────────────────────────────────────────────────────

class TestReproducibility:

    def test_deterministic_inference(self):
        torch.manual_seed(42)
        model = FaceRecognitionCNN(num_classes=5).eval()
        x     = torch.randn(1, 3, 128, 128)

        with torch.no_grad():
            out1 = model(x).clone()
            out2 = model(x).clone()

        assert torch.allclose(out1, out2), "Model is not deterministic on the same input"

    def test_training_loss_decreases(self):
        """Smoke test: loss should decrease over a few steps on a tiny dataset."""
        torch.manual_seed(0)
        model     = FaceRecognitionCNN(num_classes=3).train()
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        x      = torch.randn(8, 3, 128, 128)
        labels = torch.randint(0, 3, (8,))

        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            loss = criterion(model(x), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], "Loss did not decrease — training pipeline may be broken"
