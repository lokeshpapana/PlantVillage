"""Data split loading and verification utilities.

This module handles loading and verifying the dataset split information
from CSV files that define train/validation/test partitions.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import numpy as np


def load_split_csv(
    csv_path: Path | str,
    partition: str = "train",
    cap: Optional[int] = None,
) -> list[tuple[str, str, int]]:
    """Load image IDs from the split CSV file.

    The CSV format expected is:
    split_id,image_path,class_name,label

    Args:
        csv_path: Path to the split ID CSV file.
        partition: Which partition to load ('train', 'val', 'test').
        cap: Optional cap on images per class (for nested experiments).

    Returns:
        List of (split_id, image_path, label) tuples.

    Example:
        >>> samples = load_split_csv("b3_split_ids.csv", partition="train")
        >>> print(f"Loaded {len(samples)} training samples")
    """
    csv_path = Path(csv_path)
    if not csv_path.is_absolute():
        from ..utils.paths import get_project_root

        csv_path = get_project_root() / csv_path

    samples: list[tuple[str, str, int]] = []
    partition_samples: dict[int, list[tuple[str, str, int]]] = {}

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Check partition (may be stored as 'split' column)
            row_partition = row.get("split", row.get("partition", ""))
            if row_partition != partition:
                continue

            split_id = row["split_id"]
            image_path = row["image_path"]
            label = int(row["label"])

            if cap is not None:
                # Apply cap per class
                label_key = label
                if label_key not in partition_samples:
                    partition_samples[label_key] = []
                if len(partition_samples[label_key]) < cap:
                    partition_samples[label_key].append((split_id, image_path, label))
            else:
                samples.append((split_id, image_path, label))

    if cap is not None:
        # Flatten capped samples
        for class_samples in partition_samples.values():
            samples.extend(class_samples)

    return samples


def get_partition_items(
    csv_path: Path | str,
    partition: str,
    data_root: Optional[Path] = None,
    cap: Optional[int] = None,
) -> list[tuple[Path, int]]:
    """Get full paths and labels for a partition.

    Args:
        csv_path: Path to the split ID CSV file.
        partition: Which partition to load ('train', 'val', 'test').
        data_root: Root directory for images.
        cap: Optional cap on images per class.

    Returns:
        List of (image_path, label) tuples with full paths.

    Example:
        >>> items = get_partition_items("b3_split_ids.csv", "train")
        >>> img_path, label = items[0]
        >>> print(f"Image: {img_path.name}, Label: {label}")
    """
    from ..utils.paths import get_project_root

    if data_root is None:
        data_root = get_project_root() / "PlantVillage-Dataset"

    samples = load_split_csv(csv_path, partition, cap)

    items: list[tuple[Path, int]] = []
    for split_id, image_path, label in samples:
        # Construct full path
        if image_path.startswith("color/"):
            full_path = data_root / image_path
        else:
            full_path = data_root / "color" / image_path

        items.append((full_path, label))

    return items


def verify_split_integrity(
    csv_path: Path | str,
    data_root: Optional[Path] = None,
    check_images_exist: bool = True,
) -> dict:
    """Verify the integrity of the split file.

    Args:
        csv_path: Path to the split ID CSV file.
        data_root: Root directory for images.
        check_images_exist: Whether to verify image files exist.

    Returns:
        Dictionary with verification results:
        - total_samples: Total number of samples
        - partitions: Dict with counts per partition
        - class_counts: Dict with samples per class
        - missing_images: List of missing image paths (if check_images_exist)
        - valid: Whether the split is valid
    """
    from ..utils.paths import get_project_root

    csv_path = Path(csv_path)
    if not csv_path.is_absolute():
        csv_path = get_project_root() / csv_path

    if data_root is None:
        data_root = get_project_root() / "PlantVillage-Dataset"

    results = {
        "total_samples": 0,
        "partitions": {},
        "class_counts": {},
        "missing_images": [],
        "valid": True,
    }

    if not csv_path.exists():
        results["valid"] = False
        results["error"] = f"Split file not found: {csv_path}"
        return results

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results["total_samples"] += 1

            # Partition counts
            partition = row.get("split", row.get("partition", "unknown"))
            results["partitions"][partition] = results["partitions"].get(partition, 0) + 1

            # Class counts
            class_name = row.get("class_name", f"class_{row.get('label', 'unknown')}")
            results["class_counts"][class_name] = results["class_counts"].get(class_name, 0) + 1

            # Check image existence
            if check_images_exist:
                image_path = row.get("image_path", "")
                if image_path.startswith("color/"):
                    full_path = data_root / image_path
                else:
                    full_path = data_root / "color" / image_path

                if not full_path.exists():
                    results["missing_images"].append(str(full_path))

    if results["missing_images"]:
        results["valid"] = False
        results["error"] = f"{len(results['missing_images'])} images not found"

    return results


def get_class_mapping(csv_path: Path | str) -> tuple[dict[str, int], dict[int, str]]:
    """Get the mapping between class names and label indices.

    Args:
        csv_path: Path to the split ID CSV file.

    Returns:
        Tuple of (class_to_idx, idx_to_class) dictionaries.
    """
    from ..utils.paths import get_project_root

    csv_path = Path(csv_path)
    if not csv_path.is_absolute():
        csv_path = get_project_root() / csv_path

    class_to_idx: dict[str, int] = {}
    idx_to_class: dict[int, str] = {}

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            class_name = row.get("class_name", "")
            label = int(row.get("label", -1))

            if class_name and label >= 0:
                class_to_idx[class_name] = label
                idx_to_class[label] = class_name

    return class_to_idx, idx_to_class


def compute_class_weights(
    csv_path: Path | str,
    partition: str = "train",
    num_classes: int = 19,
) -> np.ndarray:
    """Compute class weights for handling imbalanced data.

    Args:
        csv_path: Path to the split ID CSV file.
        partition: Which partition to use for computing weights.
        num_classes: Total number of classes.

    Returns:
        Numpy array of class weights (inverse frequency).
    """
    samples = load_split_csv(csv_path, partition)

    # Count samples per class
    class_counts = np.zeros(num_classes)
    for _, _, label in samples:
        if 0 <= label < num_classes:
            class_counts[label] += 1

    # Compute inverse frequency weights
    total = len(samples)
    weights = np.zeros(num_classes)

    for i in range(num_classes):
        if class_counts[i] > 0:
            weights[i] = total / (num_classes * class_counts[i])
        else:
            weights[i] = 0.0

    # Normalize weights
    if weights.sum() > 0:
        weights = weights / weights.sum() * num_classes

    return weights
