"""PyTorch Dataset classes for plant leaf images.

This module provides Dataset implementations for:
- LeafImageDataset: Standard image dataset for MobileNetV2
- LeafProfileDataset: 1-D profile dataset for ProfileCNN
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class LeafImageDataset(Dataset):
    """PyTorch Dataset for plant leaf disease images.

    This dataset loads images from disk, applies transforms, and
    returns (image_tensor, label) pairs for training/evaluation.

    Attributes:
        samples: List of (image_path, label) tuples.
        transform: Optional image transformations.
        class_to_idx: Mapping from class name to label index.
        idx_to_class: Mapping from label index to class name.

    Example:
        >>> dataset = LeafImageDataset(samples, transform=transforms.ToTensor())
        >>> image, label = dataset[0]
        >>> print(f"Image shape: {image.shape}, Label: {label}")
    """

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform: Optional[Callable] = None,
        class_to_idx: Optional[dict[str, int]] = None,
    ) -> None:
        """Initialize the dataset.

        Args:
            samples: List of (image_path, label_index) tuples.
            transform: Optional torchvision transforms to apply.
            class_to_idx: Optional class name to index mapping.
        """
        self.samples = samples
        self.transform = transform
        self.class_to_idx = class_to_idx or {}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        # Cache for failed images
        self._failed_images: set[int] = set()

    def __len__(self) -> int:
        """Return number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Get a single sample.

        Args:
            index: Sample index.

        Returns:
            Tuple of (image_tensor, label).

        Raises:
            IndexError: If index is out of bounds.
        """
        if index < 0 or index >= len(self.samples):
            raise IndexError(f"Index {index} out of bounds for dataset of size {len(self.samples)}")

        image_path, label = self.samples[index]

        try:
            # Load image
            image = Image.open(image_path).convert("RGB")

            # Apply transforms
            if self.transform is not None:
                image = self.transform(image)

            return image, label

        except Exception as e:
            # Log error and return a placeholder
            if index not in self._failed_images:
                self._failed_images.add(index)
                print(f"Warning: Failed to load image {image_path}: {e}")

            # Return a black image with the label
            if self.transform is not None:
                # Create a dummy tensor of expected shape
                dummy = torch.zeros(3, 224, 224)
            else:
                dummy = Image.new("RGB", (224, 224), (0, 0, 0))

            return dummy if self.transform is None else (dummy, label)

    def get_class_name(self, label: int) -> str:
        """Get class name from label index.

        Args:
            label: Label index.

        Returns:
            Class name string.
        """
        return self.idx_to_class.get(label, f"class_{label}")

    def get_label(self, class_name: str) -> int:
        """Get label index from class name.

        Args:
            class_name: Class name string.

        Returns:
            Label index.
        """
        return self.class_to_idx.get(class_name, -1)

    def get_class_distribution(self) -> dict[str, int]:
        """Get the distribution of samples across classes.

        Returns:
            Dictionary mapping class names to sample counts.
        """
        distribution: dict[str, int] = {}

        for _, label in self.samples:
            class_name = self.get_class_name(label)
            distribution[class_name] = distribution.get(class_name, 0) + 1

        return distribution


class LeafProfileDataset(Dataset):
    """PyTorch Dataset for 1-D leaf profiles.

    This dataset loads pre-computed 1-D profiles (from image radial
    projections) for use with the ProfileCNN model.

    Attributes:
        profiles: Numpy array of shape (N, profile_length).
        labels: Numpy array of shape (N,) with integer labels.
        augment: Whether to apply augmentation.

    Example:
        >>> dataset = LeafProfileDataset(profiles, labels)
        >>> profile, label = dataset[0]
        >>> print(f"Profile shape: {profile.shape}, Label: {label}")
    """

    def __init__(
        self,
        profiles: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        noise_std: float = 0.01,
    ) -> None:
        """Initialize the dataset.

        Args:
            profiles: Numpy array of shape (N, profile_length).
            labels: Numpy array of shape (N,) with integer labels.
            augment: Whether to apply augmentation during training.
            noise_std: Standard deviation for Gaussian noise augmentation.
        """
        self.profiles = profiles.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.augment = augment
        self.noise_std = noise_std

        # Validate shapes
        assert len(profiles) == len(labels), "Profiles and labels must have same length"

    def __len__(self) -> int:
        """Return number of samples in the dataset."""
        return len(self.profiles)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Get a single sample.

        Args:
            index: Sample index.

        Returns:
            Tuple of (profile_tensor, label).
        """
        profile = self.profiles[index].copy()
        label = self.labels[index]

        # Apply augmentation
        if self.augment:
            profile = self._augment_profile(profile)

        # Convert to tensor (add channel dimension)
        profile_tensor = torch.from_numpy(profile).unsqueeze(0)

        return profile_tensor, label

    def _augment_profile(self, profile: np.ndarray) -> np.ndarray:
        """Apply augmentation to a profile.

        Args:
            profile: 1-D profile array.

        Returns:
            Augmented profile.
        """
        # Add Gaussian noise
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std, profile.shape)
            profile = profile + noise

        # Random horizontal flip (reverse profile)
        if np.random.random() > 0.5:
            profile = profile[::-1]

        # Random scaling
        scale = np.random.uniform(0.9, 1.1)
        profile = profile * scale

        return profile

    @staticmethod
    def compute_profile_from_image(
        image: np.ndarray,
        num_sectors: int = 256,
        num_rings: int = 128,
    ) -> np.ndarray:
        """Compute a 1-D profile from an image.

        This extracts a radial profile by computing average pixel
        values in concentric rings from the image center.

        Args:
            image: RGB image as numpy array (H, W, 3).
            num_sectors: Number of angular sectors (not used in basic version).
            num_rings: Number of concentric rings.

        Returns:
            1-D profile array of length num_rings.
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image

        h, w = gray.shape
        center_y, center_x = h // 2, w // 2
        max_radius = min(h, w) // 2

        # Create distance array from center
        y_coords, x_coords = np.ogrid[:h, :w]
        distances = np.sqrt((y_coords - center_y) ** 2 + (x_coords - center_x) ** 2)

        # Compute ring averages
        profile = np.zeros(num_rings, dtype=np.float32)

        for i in range(num_rings):
            inner_radius = (i / num_rings) * max_radius
            outer_radius = ((i + 1) / num_rings) * max_radius

            # Mask for this ring
            mask = (distances >= inner_radius) & (distances < outer_radius)

            if np.any(mask):
                profile[i] = np.mean(gray[mask])
            else:
                profile[i] = 0.0

        # Normalize to [0, 1]
        if profile.max() > profile.min():
            profile = (profile - profile.min()) / (profile.max() - profile.min())

        return profile


class CachedImageDataset(LeafImageDataset):
    """Image dataset with in-memory caching.

    This caches loaded images in memory for faster subsequent access.
    Useful for small datasets that fit in memory.
    """

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform: Optional[Callable] = None,
        class_to_idx: Optional[dict[str, int]] = None,
        cache_size: int = 1000,
    ) -> None:
        """Initialize the cached dataset.

        Args:
            samples: List of (image_path, label_index) tuples.
            transform: Optional torchvision transforms to apply.
            class_to_idx: Optional class name to index mapping.
            cache_size: Maximum number of images to cache.
        """
        super().__init__(samples, transform, class_to_idx)
        self.cache_size = cache_size
        self._cache: dict[int, torch.Tensor] = {}

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Get a single sample with caching."""
        if index in self._cache:
            return self._cache[index], self.samples[index][1]

        image, label = super().__getitem__(index)

        # Cache if space available
        if len(self._cache) < self.cache_size:
            self._cache[index] = image

        return image, label

    def clear_cache(self) -> None:
        """Clear the image cache."""
        self._cache.clear()
