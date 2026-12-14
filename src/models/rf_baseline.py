"""Random Forest baseline using HSV + LBP features.

This module provides a classical machine learning baseline that uses
HSV color histograms and LBP texture features with a Random Forest classifier.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


class HSV_LBP_RandomForest:
    """Random Forest classifier using HSV + LBP features.

    This classical ML baseline provides a comparison point for the
    deep learning models without requiring GPU resources.

    Attributes:
        model: sklearn RandomForestClassifier.
        n_estimators: Number of trees in the forest.
        max_depth: Maximum depth of trees.
        is_fitted: Whether the model has been trained.

    Example:
        >>> rf = HSV_LBP_RandomForest(n_estimators=100)
        >>> rf.fit(X_train, y_train)
        >>> predictions = rf.predict(X_test)
        >>> print(f"Accuracy: {rf.score(X_test, y_test):.4f}")
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str = "sqrt",
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        """Initialize the Random Forest classifier.

        Args:
            n_estimators: Number of trees in the forest.
            max_depth: Maximum depth of trees (None for unlimited).
            min_samples_split: Minimum samples to split a node.
            min_samples_leaf: Minimum samples in a leaf node.
            max_features: Number of features to consider for best split.
            random_state: Random seed for reproducibility.
            n_jobs: Number of parallel jobs (-1 for all cores).
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        self.is_fitted = False
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self.n_features_: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "HSV_LBP_RandomForest":
        """Fit the Random Forest classifier.

        Args:
            X: Feature matrix of shape (N, D).
            y: Labels of shape (N,).
            sample_weight: Optional sample weights.

        Returns:
            Self for method chaining.
        """
        self.model.fit(X, y, sample_weight=sample_weight)

        self.is_fitted = True
        self.classes_ = self.model.classes_
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X.shape[1] if X.ndim > 1 else 1

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Args:
            X: Feature matrix of shape (N, D).

        Returns:
            Predicted labels of shape (N,).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Args:
            X: Feature matrix of shape (N, D).

        Returns:
            Probability matrix of shape (N, num_classes).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        return self.model.predict_proba(X)

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict log probabilities.

        Args:
            X: Feature matrix of shape (N, D).

        Returns:
            Log probability matrix of shape (N, num_classes).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        return self.model.predict_log_proba(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute accuracy score.

        Args:
            X: Feature matrix.
            y: True labels.

        Returns:
            Accuracy score.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")

        return self.model.score(X, y)

    def get_feature_importance(self) -> np.ndarray:
        """Get feature importances.

        Returns:
            Array of feature importances.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted to get feature importances")

        return self.model.feature_importances_

    def get_report(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_names: Optional[list[str]] = None,
    ) -> str:
        """Generate classification report.

        Args:
            X: Feature matrix.
            y: True labels.
            target_names: Optional class names.

        Returns:
            Classification report string.
        """
        predictions = self.predict(X)
        return classification_report(y, predictions, target_names=target_names)

    def save(self, path: Path | str) -> None:
        """Save the model to disk.

        Args:
            path: File path for saving.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "is_fitted": self.is_fitted,
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "classes_": self.classes_,
                "n_classes_": self.n_classes_,
                "n_features_": self.n_features_,
            }, f)

    @classmethod
    def load(cls, path: Path | str) -> "HSV_LBP_RandomForest":
        """Load a model from disk.

        Args:
            path: File path to load from.

        Returns:
            Loaded HSV_LBP_RandomForest instance.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        instance = cls(
            n_estimators=data["n_estimators"],
            max_depth=data["max_depth"],
        )

        instance.model = data["model"]
        instance.is_fitted = data["is_fitted"]
        instance.classes_ = data["classes_"]
        instance.n_classes_ = data["n_classes_"]
        instance.n_features_ = data["n_features_"]

        return instance

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"HSV_LBP_RandomForest("
            f"n_estimators={self.n_estimators}, "
            f"max_depth={self.max_depth}, "
            f"is_fitted={self.is_fitted})"
        )


class EnsembleRandomForest:
    """Ensemble of Random Forests with different feature subsets.

    This ensemble combines predictions from multiple Random Forests
    trained on different feature subsets (HSV only, LBP only, combined).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        hsv_bins: tuple[int, int, int] = (16, 8, 8),
        lbp_radius: int = 3,
    ) -> None:
        """Initialize the ensemble.

        Args:
            n_estimators: Number of trees per forest.
            hsv_bins: HSV histogram bin counts.
            lbp_radius: LBP radius.
        """
        self.n_estimators = n_estimators
        self.hsv_bins = hsv_bins
        self.lbp_radius = lbp_radius

        # Compute feature dimensions
        self.hsv_dim = sum(hsv_bins)
        self.lbp_dim = 8 * lbp_radius + 2  # uniform LBP

        # Individual forests
        self.hsv_rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        self.lbp_rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        self.combined_rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)

        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsembleRandomForest":
        """Fit all forests.

        Args:
            X: Combined feature matrix (HSV + LBP).
            y: Labels.

        Returns:
            Self for chaining.
        """
        # Split features
        X_hsv = X[:, : self.hsv_dim]
        X_lbp = X[:, self.hsv_dim : self.hsv_dim + self.lbp_dim]

        # Fit individual forests
        self.hsv_rf.fit(X_hsv, y)
        self.lbp_rf.fit(X_lbp, y)
        self.combined_rf.fit(X, y)

        self.is_fitted = True

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using majority voting.

        Args:
            X: Combined feature matrix.

        Returns:
            Predicted labels.
        """
        if not self.is_fitted:
            raise RuntimeError("Ensemble must be fitted before prediction")

        # Split features
        X_hsv = X[:, : self.hsv_dim]
        X_lbp = X[:, self.hsv_dim : self.hsv_dim + self.lbp_dim]

        # Get predictions
        pred_hsv = self.hsv_rf.predict(X_hsv)
        pred_lbp = self.lbp_rf.predict(X_lbp)
        pred_combined = self.combined_rf.predict(X)

        # Majority voting
        predictions = np.stack([pred_hsv, pred_lbp, pred_combined], axis=0)
        final_predictions = np.apply_along_axis(
            lambda x: np.bincount(x.astype(int)).argmax(),
            axis=0,
            arr=predictions,
        )

        return final_predictions

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities by averaging.

        Args:
            X: Combined feature matrix.

        Returns:
            Averaged probability matrix.
        """
        if not self.is_fitted:
            raise RuntimeError("Ensemble must be fitted before prediction")

        X_hsv = X[:, : self.hsv_dim]
        X_lbp = X[:, self.hsv_dim : self.hsv_dim + self.lbp_dim]

        proba_hsv = self.hsv_rf.predict_proba(X_hsv)
        proba_lbp = self.lbp_rf.predict_proba(X_lbp)
        proba_combined = self.combined_rf.predict_proba(X)

        return (proba_hsv + proba_lbp + proba_combined) / 3
