"""Pytest configuration and fixtures for PlantVillage classifier tests."""

from __future__ import annotations

from pathlib import Path
from typing import Generator

import numpy as np
import pytest
import torch


@pytest.fixture
def project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture
def results_dir(project_root: Path) -> Path:
    """Get the results directory."""
    return project_root / "results"


@pytest.fixture
def sample_image() -> np.ndarray:
    """Create a sample RGB image for testing.

    Returns:
        Numpy array of shape (224, 224, 3) with random pixel values.
    """
    np.random.seed(42)
    return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def sample_batch() -> torch.Tensor:
    """Create a sample batch of images for testing.

    Returns:
        Torch tensor of shape (4, 3, 224, 224).
    """
    torch.manual_seed(42)
    return torch.randn(4, 3, 224, 224)


@pytest.fixture
def sample_labels() -> torch.Tensor:
    """Create sample labels for testing.

    Returns:
        Torch tensor of shape (4,) with class indices.
    """
    return torch.tensor([0, 1, 5, 18])


@pytest.fixture
def sample_profile() -> np.ndarray:
    """Create a sample 1-D profile for testing.

    Returns:
        Numpy array of shape (128,).
    """
    np.random.seed(42)
    profile = np.sin(np.linspace(0, 4 * np.pi, 128)) + np.random.normal(0, 0.1, 128)
    return profile.astype(np.float32)


@pytest.fixture
def sample_features() -> np.ndarray:
    """Create sample HSV + LBP features for testing.

    Returns:
        Numpy array of shape (D,) where D is the feature dimension.
    """
    np.random.seed(42)
    # HSV: 16+8+8 = 32, LBP: 26 (for radius=3, uniform)
    return np.random.rand(58).astype(np.float32)


@pytest.fixture
def mock_config_dict() -> dict:
    """Create a mock configuration dictionary.

    Returns:
        Dictionary with configuration values.
    """
    return {
        "data": {
            "data_root": "PlantVillage-Dataset",
            "split_csv": "b3_split_ids.csv",
            "image_size": [224, 224],
            "num_classes": 19,
        },
        "training": {
            "seed": 42,
            "max_epochs": 2,
            "batch_size": 16,
            "learning_rate": 0.001,
        },
        "evaluation": {
            "bootstrap_draws": 100,
            "confidence_level": 0.95,
            "recall_threshold": 0.70,
        },
    }


@pytest.fixture
def mock_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Create mock predictions and labels for testing.

    Returns:
        Tuple of (predictions, labels) arrays.
    """
    np.random.seed(42)
    n_samples = 100
    n_classes = 19

    labels = np.random.randint(0, n_classes, n_samples)
    # Make predictions mostly correct with some noise
    predictions = labels.copy()
    error_indices = np.random.choice(n_samples, size=10, replace=False)
    predictions[error_indices] = (predictions[error_indices] + 1) % n_classes

    return predictions, labels


@pytest.fixture
def device() -> str:
    """Get the available device for testing.

    Returns:
        'cuda' if available, else 'cpu'.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducibility in all tests."""
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
