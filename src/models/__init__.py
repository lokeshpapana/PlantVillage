"""Models module for PlantVillage classifier."""

from .mobilenetv2 import MobileNetV2Classifier, MobileNetV2_CBAM
from .profile_cnn import ProfileCNN
from .rf_baseline import HSV_LBP_RandomForest

__all__ = [
    "MobileNetV2Classifier",
    "MobileNetV2_CBAM",
    "ProfileCNN",
    "HSV_LBP_RandomForest",
    "get_model",
    "count_parameters",
]


def get_model(name: str, config: dict, num_classes: int = 19) -> object:
    """Factory function to create a model by name.

    Args:
        name: Model name ('mobilenetv2', 'profile_cnn', 'rf_baseline').
        config: Model configuration dictionary.
        num_classes: Number of output classes.

    Returns:
        Model instance.

    Raises:
        ValueError: If model name is unknown.

    Example:
        >>> model = get_model('mobilenetv2', {'pretrained': True}, num_classes=19)
        >>> print(count_parameters(model))
    """
    name_lower = name.lower()

    if name_lower == "mobilenetv2":
        attention = config.get("attention", False)
        if attention:
            return MobileNetV2_CBAM(num_classes=num_classes, pretrained=config.get("pretrained", True))
        else:
            return MobileNetV2Classifier(num_classes=num_classes, pretrained=config.get("pretrained", True))

    elif name_lower == "profile_cnn":
        return ProfileCNN(
            num_classes=num_classes,
            input_length=config.get("input_length", 128),
        )

    elif name_lower in ("rf_baseline", "random_forest"):
        return HSV_LBP_RandomForest(
            n_estimators=config.get("n_estimators", 100),
            max_depth=config.get("max_depth", None),
        )

    else:
        raise ValueError(
            f"Unknown model name: {name}. "
            f"Supported: mobilenetv2, profile_cnn, rf_baseline"
        )


def count_parameters(model: object) -> int:
    """Count the number of trainable parameters in a model.

    Args:
        model: PyTorch model or sklearn estimator.

    Returns:
        Number of trainable parameters.

    Example:
        >>> model = MobileNetV2Classifier(num_classes=19)
        >>> print(f"Parameters: {count_parameters(model):,}")
    """
    if hasattr(model, "parameters"):
        # PyTorch model
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        # sklearn or other model - estimate from attributes
        return 0  # Classical models don't have a fixed parameter count
