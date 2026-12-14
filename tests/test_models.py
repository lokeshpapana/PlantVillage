"""Tests for the models module."""

from __future__ import annotations

import pytest
import torch

from src.models import (
    MobileNetV2Classifier,
    MobileNetV2_CBAM,
    ProfileCNN,
    HSV_LBP_RandomForest,
    get_model,
    count_parameters,
)


class TestMobileNetV2Classifier:
    """Tests for MobileNetV2Classifier."""

    def test_model_creation(self) -> None:
        """Test creating the model."""
        model = MobileNetV2Classifier(num_classes=19)

        assert model.num_classes == 19

    def test_forward_pass(self, sample_batch: torch.Tensor) -> None:
        """Test forward pass."""
        model = MobileNetV2Classifier(num_classes=19)
        model.eval()

        with torch.no_grad():
            output = model(sample_batch)

        assert output.shape == (4, 19)

    def test_parameter_count(self) -> None:
        """Test parameter count is reasonable."""
        model = MobileNetV2Classifier(num_classes=19)
        num_params = count_parameters(model)

        # Should be small since backbone is frozen
        assert num_params < 500000

    def test_frozen_backbone(self) -> None:
        """Test that backbone is frozen by default."""
        model = MobileNetV2Classifier(num_classes=19, freeze_backbone=True)

        backbone_frozen = all(not p.requires_grad for p in model.backbone.parameters())
        assert backbone_frozen

    def test_unfrozen_backbone(self) -> None:
        """Test unfrozen backbone."""
        model = MobileNetV2Classifier(num_classes=19, freeze_backbone=False)

        backbone_trainable = any(p.requires_grad for p in model.backbone.parameters())
        assert backbone_trainable

    def test_get_features(self, sample_batch: torch.Tensor) -> None:
        """Test feature extraction."""
        model = MobileNetV2Classifier(num_classes=19)
        model.eval()

        with torch.no_grad():
            features = model.get_features(sample_batch)

        assert features.shape == (4, 1280)


class TestMobileNetV2_CBAM:
    """Tests for MobileNetV2_CBAM."""

    def test_model_creation(self) -> None:
        """Test creating the model with CBAM."""
        model = MobileNetV2_CBAM(num_classes=19)

        assert model.num_classes == 19

    def test_forward_pass(self, sample_batch: torch.Tensor) -> None:
        """Test forward pass with attention."""
        model = MobileNetV2_CBAM(num_classes=19)
        model.eval()

        with torch.no_grad():
            output = model(sample_batch)

        assert output.shape == (4, 19)

    def test_freeze_backbone(self) -> None:
        """Test freezing backbone."""
        model = MobileNetV2_CBAM(num_classes=19)
        model.freeze_backbone()

        backbone_frozen = all(not p.requires_grad for p in model.backbone.parameters())
        assert backbone_frozen


class TestProfileCNN:
    """Tests for ProfileCNN."""

    def test_model_creation(self) -> None:
        """Test creating the model."""
        model = ProfileCNN(num_classes=19, input_length=128)

        assert model.num_classes == 19

    def test_forward_pass(self) -> None:
        """Test forward pass."""
        model = ProfileCNN(num_classes=19, input_length=128)
        model.eval()

        # Create sample input (batch, channel, length)
        x = torch.randn(4, 1, 128)

        with torch.no_grad():
            output = model(x)

        assert output.shape == (4, 19)

    def test_forward_pass_2d_input(self) -> None:
        """Test forward pass with 2D input (auto-adds channel)."""
        model = ProfileCNN(num_classes=19, input_length=128)
        model.eval()

        # Create 2D input (batch, length)
        x = torch.randn(4, 128)

        with torch.no_grad():
            output = model(x)

        assert output.shape == (4, 19)

    def test_parameter_count(self) -> None:
        """Test parameter count is under 250K."""
        model = ProfileCNN(num_classes=19, input_length=128)
        num_params = model.count_parameters()

        assert num_params <= 250000

    def test_small_variant(self) -> None:
        """Test small variant."""
        model = ProfileCNN.Small(num_classes=19)
        model.eval()

        x = torch.randn(2, 1, 128)

        with torch.no_grad():
            output = model(x)

        assert output.shape == (2, 19)


class TestHSV_LBP_RandomForest:
    """Tests for HSV_LBP_RandomForest."""

    def test_model_creation(self) -> None:
        """Test creating the model."""
        model = HSV_LBP_RandomForest(n_estimators=10)

        assert model.n_estimators == 10
        assert not model.is_fitted

    def test_fit_and_predict(self, sample_features: np.ndarray) -> None:
        """Test fitting and predicting."""
        import numpy as np

        # Create training data
        n_samples = 50
        n_features = sample_features.shape[0]

        X = np.random.rand(n_samples, n_features).astype(np.float32)
        y = np.random.randint(0, 19, n_samples)

        model = HSV_LBP_RandomForest(n_estimators=10)
        model.fit(X, y)

        assert model.is_fitted

        # Predict
        X_test = np.random.rand(5, n_features).astype(np.float32)
        predictions = model.predict(X_test)

        assert predictions.shape == (5,)

    def test_predict_proba(self) -> None:
        """Test probability predictions."""
        import numpy as np

        n_samples = 50
        n_features = 58

        X = np.random.rand(n_samples, n_features).astype(np.float32)
        y = np.random.randint(0, 5, n_samples)  # 5 classes

        model = HSV_LBP_RandomForest(n_estimators=10)
        model.fit(X, y)

        X_test = np.random.rand(3, n_features).astype(np.float32)
        proba = model.predict_proba(X_test)

        assert proba.shape == (3, 5)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_save_and_load(self, tmp_path) -> None:
        """Test saving and loading the model."""
        import numpy as np

        n_samples = 20
        n_features = 58

        X = np.random.rand(n_samples, n_features).astype(np.float32)
        y = np.random.randint(0, 5, n_samples)

        model = HSV_LBP_RandomForest(n_estimators=10)
        model.fit(X, y)

        # Save
        save_path = tmp_path / "model.pkl"
        model.save(save_path)

        # Load
        loaded_model = HSV_LBP_RandomForest.load(save_path)

        assert loaded_model.is_fitted
        assert loaded_model.n_estimators == 10


class TestGetModel:
    """Tests for the model factory function."""

    def test_get_mobilenetv2(self) -> None:
        """Test getting MobileNetV2 model."""
        model = get_model("mobilenetv2", {"pretrained": False}, num_classes=19)

        assert isinstance(model, MobileNetV2Classifier)

    def test_get_mobilenetv2_cbam(self) -> None:
        """Test getting MobileNetV2 with CBAM."""
        model = get_model("mobilenetv2", {"pretrained": False, "attention": True}, num_classes=19)

        assert isinstance(model, MobileNetV2_CBAM)

    def test_get_profile_cnn(self) -> None:
        """Test getting ProfileCNN model."""
        model = get_model("profile_cnn", {"input_length": 128}, num_classes=19)

        assert isinstance(model, ProfileCNN)

    def test_get_rf_baseline(self) -> None:
        """Test getting Random Forest model."""
        model = get_model("rf_baseline", {}, num_classes=19)

        assert isinstance(model, HSV_LBP_RandomForest)

    def test_get_unknown_model(self) -> None:
        """Test getting unknown model raises error."""
        with pytest.raises(ValueError):
            get_model("unknown_model", {}, num_classes=19)


class TestCountParameters:
    """Tests for count_parameters function."""

    def test_count_mobilenetv2_params(self) -> None:
        """Test counting MobileNetV2 parameters."""
        model = MobileNetV2Classifier(num_classes=19)
        num_params = count_parameters(model)

        assert num_params > 0
        assert isinstance(num_params, int)

    def test_count_profile_cnn_params(self) -> None:
        """Test counting ProfileCNN parameters."""
        model = ProfileCNN(num_classes=19)
        num_params = count_parameters(model)

        assert num_params > 0
        assert num_params <= 250000
