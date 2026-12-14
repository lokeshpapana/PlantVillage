"""Tests for the data module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import (
    LeafImageDataset,
    LeafProfileDataset,
    extract_hsv_histogram,
    extract_lbp_features,
    extract_features,
)


class TestLeafImageDataset:
    """Tests for LeafImageDataset."""

    def test_dataset_creation(self, tmp_path: Path) -> None:
        """Test creating a dataset."""
        # Create dummy images
        from PIL import Image

        img_dir = tmp_path / "images"
        img_dir.mkdir()

        for i in range(4):
            img = Image.new("RGB", (224, 224), color=(i * 50, i * 50, i * 50))
            img.save(img_dir / f"img_{i}.jpg")

        samples = [
            (img_dir / "img_0.jpg", 0),
            (img_dir / "img_1.jpg", 1),
            (img_dir / "img_2.jpg", 0),
            (img_dir / "img_3.jpg", 1),
        ]

        dataset = LeafImageDataset(samples)

        assert len(dataset) == 4

    def test_dataset_getitem(self, tmp_path: Path) -> None:
        """Test getting items from dataset."""
        from PIL import Image

        img_dir = tmp_path / "images"
        img_dir.mkdir()

        img = Image.new("RGB", (224, 224), color=(100, 100, 100))
        img.save(img_dir / "test.jpg")

        samples = [(img_dir / "test.jpg", 5)]

        dataset = LeafImageDataset(samples)
        image, label = dataset[0]

        assert label == 5
        assert isinstance(image, Image.Image)

    def test_dataset_with_transform(self, tmp_path: Path) -> None:
        """Test dataset with transforms."""
        from PIL import Image
        from torchvision import transforms

        img_dir = tmp_path / "images"
        img_dir.mkdir()

        img = Image.new("RGB", (224, 224), color=(100, 100, 100))
        img.save(img_dir / "test.jpg")

        samples = [(img_dir / "test.jpg", 5)]

        transform = transforms.Compose([
            transforms.ToTensor(),
        ])

        dataset = LeafImageDataset(samples, transform=transform)
        image, label = dataset[0]

        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 224, 224)
        assert label == 5

    def test_class_distribution(self, tmp_path: Path) -> None:
        """Test getting class distribution."""
        from PIL import Image

        img_dir = tmp_path / "images"
        img_dir.mkdir()

        for i in range(10):
            img = Image.new("RGB", (224, 224))
            img.save(img_dir / f"img_{i}.jpg")

        samples = [
            (img_dir / "img_0.jpg", 0),
            (img_dir / "img_1.jpg", 0),
            (img_dir / "img_2.jpg", 0),
            (img_dir / "img_3.jpg", 1),
            (img_dir / "img_4.jpg", 1),
        ]

        class_to_idx = {"class_0": 0, "class_1": 1}

        dataset = LeafImageDataset(samples, class_to_idx=class_to_idx)
        distribution = dataset.get_class_distribution()

        assert distribution["class_0"] == 3
        assert distribution["class_1"] == 2


class TestLeafProfileDataset:
    """Tests for LeafProfileDataset."""

    def test_dataset_creation(self) -> None:
        """Test creating a profile dataset."""
        profiles = np.random.rand(10, 128).astype(np.float32)
        labels = np.random.randint(0, 19, 10)

        dataset = LeafProfileDataset(profiles, labels)

        assert len(dataset) == 10

    def test_dataset_getitem(self) -> None:
        """Test getting items from profile dataset."""
        profiles = np.random.rand(5, 128).astype(np.float32)
        labels = np.array([0, 1, 2, 3, 4])

        dataset = LeafProfileDataset(profiles, labels)
        profile, label = dataset[0]

        assert isinstance(profile, torch.Tensor)
        assert profile.shape == (1, 128)
        assert label == 0

    def test_dataset_with_augmentation(self) -> None:
        """Test dataset with augmentation."""
        profiles = np.random.rand(5, 128).astype(np.float32)
        labels = np.array([0, 1, 2, 3, 4])

        dataset = LeafProfileDataset(profiles, labels, augment=True)

        # Get same item twice - should be different due to augmentation
        profile1, _ = dataset[0]
        profile2, _ = dataset[0]

        # With augmentation and noise, values should differ
        assert not torch.allclose(profile1, profile2, atol=1e-5)

    def test_compute_profile_from_image(self, sample_image: np.ndarray) -> None:
        """Test computing profile from image."""
        profile = LeafProfileDataset.compute_profile_from_image(sample_image)

        assert profile.shape == (128,)
        assert profile.min() >= 0
        assert profile.max() <= 1


class TestFeatureExtraction:
    """Tests for feature extraction functions."""

    def test_extract_hsv_histogram(self, sample_image: np.ndarray) -> None:
        """Test HSV histogram extraction."""
        features = extract_hsv_histogram(sample_image)

        assert features.shape == (32,)  # 16 + 8 + 8 bins
        assert np.all(features >= 0)
        assert np.isclose(features.sum(), 1.0)  # Normalized

    def test_extract_hsv_histogram_custom_bins(self, sample_image: np.ndarray) -> None:
        """Test HSV histogram with custom bins."""
        features = extract_hsv_histogram(sample_image, bins=(8, 4, 4))

        assert features.shape == (16,)  # 8 + 4 + 4 bins

    def test_extract_lbp_features(self, sample_image: np.ndarray) -> None:
        """Test LBP feature extraction."""
        features = extract_lbp_features(sample_image, radius=3)

        # For uniform LBP with radius=3: n_points + 2 = 24 + 2 = 26
        assert features.shape[0] > 0
        assert np.all(features >= 0)

    def test_extract_features(self, sample_image: np.ndarray) -> None:
        """Test combined feature extraction."""
        features = extract_features(
            sample_image,
            include_hsv=True,
            include_lbp=True,
        )

        # Should have HSV (32) + LBP (26) = 58 features
        assert features.shape[0] > 0

    def test_extract_features_hsv_only(self, sample_image: np.ndarray) -> None:
        """Test HSV-only feature extraction."""
        features = extract_features(
            sample_image,
            include_hsv=True,
            include_lbp=False,
        )

        assert features.shape[0] == 32  # HSV only

    def test_extract_features_lbp_only(self, sample_image: np.ndarray) -> None:
        """Test LBP-only feature extraction."""
        features = extract_features(
            sample_image,
            include_hsv=False,
            include_lbp=True,
        )

        assert features.shape[0] > 0  # LBP features

    def test_extract_features_consistency(self, sample_image: np.ndarray) -> None:
        """Test that feature extraction is consistent."""
        features1 = extract_features(sample_image)
        features2 = extract_features(sample_image)

        np.testing.assert_array_almost_equal(features1, features2)
