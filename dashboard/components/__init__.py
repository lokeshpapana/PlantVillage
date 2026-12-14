"""Dashboard components for PlantVillage classifier."""

from .model_comparison import render_model_comparison
from .per_class_metrics import render_per_class_metrics
from .confusion_matrix import render_confusion_matrix
from .bootstrap_ci import render_bootstrap_ci
from .cap_progression import render_cap_progression

__all__ = [
    "render_model_comparison",
    "render_per_class_metrics",
    "render_confusion_matrix",
    "render_bootstrap_ci",
    "render_cap_progression",
]
