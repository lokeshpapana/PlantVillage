"""Feature extraction for classical machine learning baselines.

This module provides feature extraction functions for the HSV + LBP
Random Forest baseline model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


def extract_hsv_histogram(
    image: np.ndarray,
    bins: tuple[int, int, int] = (16, 8, 8),
    normalize: bool = True,
) -> np.ndarray:
    """Extract HSV color histogram features from an image.

    Args:
        image: RGB image as numpy array (H, W, 3) with values in [0, 255].
        bins: Number of bins for (H, S, V) channels.
        normalize: Whether to L1-normalize the histogram.

    Returns:
        Flattened HSV histogram features.

    Example:
        >>> image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        >>> features = extract_hsv_histogram(image)
        >>> print(f"HSV features: {features.shape}")
    """
    # OpenCV is faster when installed, but it is optional for the classical
    # baseline. PIL provides a dependency-light fallback with the same channel
    # ordering and 8-bit range.
    try:
        from cv2 import cvtColor, COLOR_RGB2HSV
        hsv = cvtColor(image, COLOR_RGB2HSV)
        ranges = ((0, 180), (0, 256), (0, 256))
    except ImportError:
        hsv = np.asarray(Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").convert("HSV"))
        ranges = ((0, 256), (0, 256), (0, 256))

    # Compute histogram for each channel
    h_hist, _ = np.histogram(hsv[:, :, 0], bins=bins[0], range=ranges[0])
    s_hist, _ = np.histogram(hsv[:, :, 1], bins=bins[1], range=ranges[1])
    v_hist, _ = np.histogram(hsv[:, :, 2], bins=bins[2], range=ranges[2])

    # Concatenate histograms
    features = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)

    # Normalize
    if normalize and features.sum() > 0:
        features = features / features.sum()

    return features


def extract_lbp_features(
    image: np.ndarray,
    radius: int = 3,
    n_points: Optional[int] = None,
    method: str = "uniform",
    normalize: bool = True,
) -> np.ndarray:
    """Extract Local Binary Pattern (LBP) texture features.

    Args:
        image: RGB or grayscale image as numpy array.
        radius: LBP radius.
        n_points: Number of LBP sampling points (default: 8 * radius).
        method: LBP method ('default', 'ror', 'uniform', 'nri_uniform', 'var').
        normalize: Whether to normalize the histogram.

    Returns:
        LBP histogram features.

    Example:
        >>> image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        >>> features = extract_lbp_features(image)
        >>> print(f"LBP features: {features.shape}")
    """
    try:
        from skimage.feature import local_binary_pattern
    except ImportError:
        # Fallback to a simple LBP implementation
        return _simple_lbp_features(image, radius, normalize)

    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = np.mean(image, axis=2).astype(np.uint8)
    else:
        gray = image

    if n_points is None:
        n_points = 8 * radius

    # Compute LBP
    lbp = local_binary_pattern(gray, n_points, radius, method=method)

    # Compute histogram
    if method == "uniform":
        # Uniform LBP has n_points + 2 unique values
        n_bins = n_points + 2
    else:
        n_bins = 2**n_points

    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))

    features = hist.astype(np.float32)

    # Normalize
    if normalize and features.sum() > 0:
        features = features / features.sum()

    return features


def _simple_lbp_features(image: np.ndarray, radius: int = 3, normalize: bool = True) -> np.ndarray:
    """Simple LBP implementation when skimage is not available.

    This is a basic 8-neighbor LBP implementation.
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = np.mean(image, axis=2).astype(np.uint8)
    else:
        gray = image

    h, w = gray.shape

    # Compute simple 8-neighbor LBP
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            center = gray[i, j]
            code = 0
            code |= (gray[i - 1, j - 1] >= center) << 7
            code |= (gray[i - 1, j] >= center) << 6
            code |= (gray[i - 1, j + 1] >= center) << 5
            code |= (gray[i, j + 1] >= center) << 4
            code |= (gray[i + 1, j + 1] >= center) << 3
            code |= (gray[i + 1, j] >= center) << 2
            code |= (gray[i + 1, j - 1] >= center) << 1
            code |= (gray[i, j - 1] >= center) << 0
            lbp[i - 1, j - 1] = code

    # Compute histogram (256 bins for 8-bit LBP)
    hist = np.bincount(lbp.flatten(), minlength=256).astype(np.float32)

    # Normalize
    if normalize and hist.sum() > 0:
        hist = hist / hist.sum()

    return hist


def extract_features(
    image: np.ndarray,
    include_hsv: bool = True,
    include_lbp: bool = True,
    hsv_bins: tuple[int, int, int] = (16, 8, 8),
    lbp_radius: int = 3,
) -> np.ndarray:
    """Extract combined HSV + LBP features from an image.

    This is the main feature extraction function used by the
    Random Forest baseline model.

    Args:
        image: RGB image as numpy array (H, W, 3) with values in [0, 255].
        include_hsv: Whether to include HSV histogram features.
        include_lbp: Whether to include LBP texture features.
        hsv_bins: Number of bins for HSV channels.
        lbp_radius: Radius for LBP computation.

    Returns:
        Combined feature vector.

    Example:
        >>> image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        >>> features = extract_features(image)
        >>> print(f"Combined features: {features.shape}")
    """
    features_list: list[np.ndarray] = []

    if include_hsv:
        hsv_features = extract_hsv_histogram(image, bins=hsv_bins)
        features_list.append(hsv_features)

    if include_lbp:
        lbp_features = extract_lbp_features(image, radius=lbp_radius)
        features_list.append(lbp_features)

    if features_list:
        return np.concatenate(features_list)
    else:
        return np.array([], dtype=np.float32)


def extract_features_batch(
    image_paths: list[Path],
    include_hsv: bool = True,
    include_lbp: bool = True,
    image_size: tuple[int, int] = (224, 224),
) -> tuple[np.ndarray, list[int]]:
    """Extract features from a batch of images.

    Args:
        image_paths: List of image file paths.
        include_hsv: Whether to include HSV features.
        include_lbp: Whether to include LBP features.
        image_size: Target size for image resizing.

    Returns:
        Tuple of (feature_matrix, failed_indices).
        feature_matrix has shape (N, feature_dim).
        failed_indices contains indices of images that failed to load.
    """
    features_list: list[np.ndarray] = []
    failed_indices: list[int] = []

    for i, path in enumerate(image_paths):
        try:
            # Load image
            image = Image.open(path).convert("RGB")
            image = image.resize(image_size)
            image_array = np.array(image)

            # Extract features
            features = extract_features(image_array, include_hsv, include_lbp)
            features_list.append(features)

        except Exception as e:
            print(f"Warning: Failed to extract features from {path}: {e}")
            failed_indices.append(i)

    if features_list:
        feature_matrix = np.stack(features_list, axis=0)
    else:
        feature_matrix = np.array([], dtype=np.float32).reshape(0, 0)

    return feature_matrix, failed_indices


def get_feature_dimension(
    include_hsv: bool = True,
    include_lbp: bool = True,
    hsv_bins: tuple[int, int, int] = (16, 8, 8),
    lbp_radius: int = 3,
) -> int:
    """Get the total feature dimension.

    Args:
        include_hsv: Whether HSV features are included.
        include_lbp: Whether LBP features are included.
        hsv_bins: Number of bins for HSV channels.
        lbp_radius: Radius for LBP computation.

    Returns:
        Total number of features.
    """
    dim = 0

    if include_hsv:
        dim += sum(hsv_bins)

    if include_lbp:
        # Uniform LBP: n_points + 2 bins
        n_points = 8 * lbp_radius
        dim += n_points + 2

    return dim
