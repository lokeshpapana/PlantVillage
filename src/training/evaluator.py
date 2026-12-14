"""Evaluation utilities for model assessment.

This module provides an Evaluator class for computing metrics,
bootstrap confidence intervals, and paired statistical comparisons.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader


class Evaluator:
    """Evaluator for computing model metrics and statistics.

    This class handles test evaluation, per-class metrics, bootstrap
    confidence intervals, and paired statistical comparisons.

    Example:
        >>> evaluator = Evaluator(model, device='cuda')
        >>> results = evaluator.evaluate(test_loader)
        >>> print(f"Test accuracy: {results['accuracy']:.4f}")
    """

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device = "cpu",
        num_classes: int = 19,
    ) -> None:
        """Initialize the evaluator.

        Args:
            model: Trained PyTorch model.
            device: Device for inference.
            num_classes: Number of classes.
        """
        self.model = model
        self.device = torch.device(device)
        self.num_classes = num_classes

    @torch.no_grad()
    def evaluate(
        self,
        data_loader: DataLoader,
        return_predictions: bool = False,
    ) -> dict:
        """Evaluate the model on a dataset.

        Args:
            data_loader: Data loader for evaluation.
            return_predictions: Whether to return raw predictions.

        Returns:
            Dictionary with evaluation metrics.
        """
        self.model.to(self.device)
        self.model.eval()

        all_predictions = []
        all_labels = []
        all_probabilities = []

        inference_start = time.time()

        for data, target in data_loader:
            data = data.to(self.device)

            output = self.model(data)

            # Get predictions
            probabilities = torch.softmax(output, dim=1)
            _, predicted = output.max(1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(target.numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

        inference_time = time.time() - inference_start

        predictions = np.array(all_predictions)
        labels = np.array(all_labels)
        probabilities = np.array(all_probabilities)

        # Compute metrics
        results = {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
            "macro_recall": recall_score(labels, predictions, average="macro", zero_division=0),
            "macro_precision": precision_score(labels, predictions, average="macro", zero_division=0),
            "inference_seconds": inference_time,
            "num_samples": len(labels),
        }

        # Per-class metrics
        per_class_recall = recall_score(labels, predictions, average=None, zero_division=0)
        per_class_precision = precision_score(labels, predictions, average=None, zero_division=0)
        per_class_f1 = f1_score(labels, predictions, average=None, zero_division=0)

        results["per_class_recall"] = per_class_recall.tolist()
        results["per_class_precision"] = per_class_precision.tolist()
        results["per_class_f1"] = per_class_f1.tolist()

        # Confusion matrix
        results["confusion_matrix"] = confusion_matrix(labels, predictions).tolist()

        if return_predictions:
            results["predictions"] = predictions.tolist()
            results["labels"] = labels.tolist()
            results["probabilities"] = probabilities.tolist()

        return results

    def bootstrap_confidence_intervals(
        self,
        data_loader: DataLoader,
        n_draws: int = 1000,
        confidence_level: float = 0.95,
        seed: int = 42,
    ) -> dict:
        """Compute bootstrap confidence intervals for metrics.

        Args:
            data_loader: Data loader for evaluation.
            n_draws: Number of bootstrap draws.
            confidence_level: Confidence level (e.g., 0.95 for 95% CI).
            seed: Random seed for reproducibility.

        Returns:
            Dictionary with confidence intervals for each metric.
        """
        np.random.seed(seed)

        # First, get all predictions
        results = self.evaluate(data_loader, return_predictions=True)
        predictions = np.array(results["predictions"])
        labels = np.array(results["labels"])

        n_samples = len(labels)

        # Bootstrap resampling
        bootstrap_accuracies = []
        bootstrap_f1s = []
        bootstrap_recalls = []

        for _ in range(n_draws):
            # Sample with replacement
            indices = np.random.choice(n_samples, n_samples, replace=True)

            boot_labels = labels[indices]
            boot_predictions = predictions[indices]

            bootstrap_accuracies.append(accuracy_score(boot_labels, boot_predictions))
            bootstrap_f1s.append(f1_score(boot_labels, boot_predictions, average="macro", zero_division=0))
            bootstrap_recalls.append(recall_score(boot_labels, boot_predictions, average="macro", zero_division=0))

        # Compute confidence intervals
        alpha = 1 - confidence_level
        lower_percentile = 100 * alpha / 2
        upper_percentile = 100 * (1 - alpha / 2)

        ci_results = {
            "accuracy": {
                "mean": np.mean(bootstrap_accuracies),
                "std": np.std(bootstrap_accuracies),
                "ci_lower": np.percentile(bootstrap_accuracies, lower_percentile),
                "ci_upper": np.percentile(bootstrap_accuracies, upper_percentile),
            },
            "macro_f1": {
                "mean": np.mean(bootstrap_f1s),
                "std": np.std(bootstrap_f1s),
                "ci_lower": np.percentile(bootstrap_f1s, lower_percentile),
                "ci_upper": np.percentile(bootstrap_f1s, upper_percentile),
            },
            "macro_recall": {
                "mean": np.mean(bootstrap_recalls),
                "std": np.std(bootstrap_recalls),
                "ci_lower": np.percentile(bootstrap_recalls, lower_percentile),
                "ci_upper": np.percentile(bootstrap_recalls, upper_percentile),
            },
            "n_draws": n_draws,
            "confidence_level": confidence_level,
        }

        # Per-class recall confidence intervals
        per_class_recall_samples = []
        for _ in range(n_draws):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            boot_labels = labels[indices]
            boot_predictions = predictions[indices]
            per_class_recall_samples.append(
                recall_score(boot_labels, boot_predictions, average=None, zero_division=0)
            )

        per_class_recall_samples = np.array(per_class_recall_samples)
        ci_results["per_class_recall_ci"] = {
            "ci_lower": np.percentile(per_class_recall_samples, lower_percentile, axis=0).tolist(),
            "ci_upper": np.percentile(per_class_recall_samples, upper_percentile, axis=0).tolist(),
        }

        return ci_results

    @staticmethod
    def paired_differences(
        predictions_a: np.ndarray,
        predictions_b: np.ndarray,
        labels: np.ndarray,
        n_draws: int = 1000,
        confidence_level: float = 0.95,
        seed: int = 42,
    ) -> dict:
        """Compute paired bootstrap differences between two models.

        Args:
            predictions_a: Predictions from model A.
            predictions_b: Predictions from model B.
            labels: True labels.
            n_draws: Number of bootstrap draws.
            confidence_level: Confidence level.
            seed: Random seed.

        Returns:
            Dictionary with paired comparison results.
        """
        np.random.seed(seed)

        n_samples = len(labels)
        alpha = 1 - confidence_level
        lower_percentile = 100 * alpha / 2
        upper_percentile = 100 * (1 - alpha / 2)

        # Compute point estimates
        acc_a = accuracy_score(labels, predictions_a)
        acc_b = accuracy_score(labels, predictions_b)
        diff = acc_a - acc_b

        # Bootstrap differences
        bootstrap_diffs = []

        for _ in range(n_draws):
            indices = np.random.choice(n_samples, n_samples, replace=True)

            boot_labels = labels[indices]
            boot_pred_a = predictions_a[indices]
            boot_pred_b = predictions_b[indices]

            boot_acc_a = accuracy_score(boot_labels, boot_pred_a)
            boot_acc_b = accuracy_score(boot_labels, boot_pred_b)

            bootstrap_diffs.append(boot_acc_a - boot_acc_b)

        bootstrap_diffs = np.array(bootstrap_diffs)

        results = {
            "accuracy_a": acc_a,
            "accuracy_b": acc_b,
            "difference": diff,
            "difference_percent": diff * 100,
            "ci_lower": np.percentile(bootstrap_diffs, lower_percentile),
            "ci_upper": np.percentile(bootstrap_diffs, upper_percentile),
            "significant": not (np.percentile(bootstrap_diffs, lower_percentile) <= 0 <= np.percentile(bootstrap_diffs, upper_percentile)),
            "n_draws": n_draws,
            "confidence_level": confidence_level,
        }

        return results

    def save_results(
        self,
        results: dict,
        output_path: Path | str,
    ) -> Path:
        """Save evaluation results to JSON.

        Args:
            results: Results dictionary.
            output_path: Output file path.

        Returns:
            Path to saved file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)

        return output_path

    def compute_class_recalls(
        self,
        data_loader: DataLoader,
        recall_threshold: float = 0.70,
    ) -> dict:
        """Compute per-class recall and check against threshold.

        Args:
            data_loader: Data loader for evaluation.
            recall_threshold: Minimum acceptable recall.

        Returns:
            Dictionary with per-class recall analysis.
        """
        results = self.evaluate(data_loader)

        per_class_recall = np.array(results["per_class_recall"])
        meets_threshold = per_class_recall >= recall_threshold

        analysis = {
            "per_class_recall": per_class_recall.tolist(),
            "meets_threshold": meets_threshold.tolist(),
            "num_classes_meeting_threshold": int(meets_threshold.sum()),
            "total_classes": self.num_classes,
            "recall_threshold": recall_threshold,
            "all_classes_meet_threshold": bool(meets_threshold.all()),
            "min_recall": float(per_class_recall.min()),
            "max_recall": float(per_class_recall.max()),
            "mean_recall": float(per_class_recall.mean()),
        }

        return analysis


def leaf_group_bootstrap(
    predictions: np.ndarray,
    labels: np.ndarray,
    leaf_ids: np.ndarray,
    n_draws: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict:
    """Perform leaf-group bootstrap for per-class recall CI.

    This bootstrap method resamples at the leaf (image) group level
    rather than individual samples, accounting for potential correlation.

    Args:
        predictions: Model predictions.
        labels: True labels.
        leaf_ids: Group IDs for each sample.
        n_draws: Number of bootstrap draws.
        confidence_level: Confidence level.
        seed: Random seed.

    Returns:
        Dictionary with per-class recall confidence intervals.
    """
    np.random.seed(seed)

    unique_leaves = np.unique(leaf_ids)
    n_leaves = len(unique_leaves)

    # Map leaf to samples
    leaf_to_samples = {}
    for i, leaf_id in enumerate(leaf_ids):
        if leaf_id not in leaf_to_samples:
            leaf_to_samples[leaf_id] = []
        leaf_to_samples[leaf_id].append(i)

    # Get number of classes
    num_classes = max(labels.max(), predictions.max()) + 1

    # Bootstrap
    per_class_recall_samples = []

    for _ in range(n_draws):
        # Sample leaves with replacement
        sampled_leaves = np.random.choice(unique_leaves, n_leaves, replace=True)

        # Collect samples from sampled leaves
        boot_indices = []
        for leaf_id in sampled_leaves:
            boot_indices.extend(leaf_to_samples[leaf_id])

        boot_labels = labels[boot_indices]
        boot_predictions = predictions[boot_indices]

        per_class_recall_samples.append(
            recall_score(boot_labels, boot_predictions, average=None, zero_division=0)
        )

    per_class_recall_samples = np.array(per_class_recall_samples)

    # Compute confidence intervals
    alpha = 1 - confidence_level
    lower_percentile = 100 * alpha / 2
    upper_percentile = 100 * (1 - alpha / 2)

    results = {
        "ci_lower": np.percentile(per_class_recall_samples, lower_percentile, axis=0).tolist(),
        "ci_upper": np.percentile(per_class_recall_samples, upper_percentile, axis=0).tolist(),
        "mean_recall": per_class_recall_samples.mean(axis=0).tolist(),
        "n_draws": n_draws,
        "confidence_level": confidence_level,
    }

    return results
