"""MobileNetV2-based classifiers for plant disease classification.

This module provides:
- MobileNetV2Classifier: Standard MobileNetV2 with frozen backbone + custom head
- MobileNetV2_CBAM: MobileNetV2 with Convolutional Block Attention Module
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


def _load_backbone(pretrained: bool):
    """Load ImageNet weights when available, otherwise keep the model usable offline."""
    if not pretrained:
        return mobilenet_v2(weights=None)
    try:
        return mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    except (OSError, RuntimeError, ValueError) as exc:
        # Model construction should not fail just because a cache is read-only or
        # the machine has no network access. Training can still proceed from a
        # random initialization, and callers can log the fallback if desired.
        import warnings
        warnings.warn(f"Pretrained MobileNetV2 unavailable; using random weights: {exc}", RuntimeWarning)
        return mobilenet_v2(weights=None)


class MobileNetV2Classifier(nn.Module):
    """MobileNetV2-based image classifier with frozen backbone.

    This model uses a pretrained MobileNetV2 backbone with frozen weights
    and a custom classification head for plant disease classification.

    Attributes:
        backbone: MobileNetV2 feature extractor (frozen).
        classifier: Custom classification head.
        num_classes: Number of output classes.

    Example:
        >>> model = MobileNetV2Classifier(num_classes=19, pretrained=True)
        >>> x = torch.randn(1, 3, 224, 224)
        >>> output = model(x)
        >>> print(output.shape)
        torch.Size([1, 19])
    """

    def __init__(
        self,
        num_classes: int = 19,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.2,
    ) -> None:
        """Initialize the MobileNetV2 classifier.

        Args:
            num_classes: Number of output classes.
            pretrained: Whether to use pretrained ImageNet weights.
            freeze_backbone: Whether to freeze backbone weights.
            dropout_rate: Dropout rate in the classifier head.
        """
        super().__init__()

        self.num_classes = num_classes

        # Load pretrained MobileNetV2
        backbone = _load_backbone(pretrained)

        # Extract features (remove classifier)
        self.backbone = backbone.features

        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Get the number of features from the last layer
        # MobileNetV2 features output: 1280 channels
        last_conv_out_channels = 1280

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(last_conv_out_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

        # Initialize classifier weights
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize classifier weights using Kaiming initialization."""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (N, 3, H, W).

        Returns:
            Output logits of shape (N, num_classes).
        """
        # Extract features
        features = self.backbone(x)

        # Global average pooling
        # features shape: (N, 1280, 7, 7) for 224x224 input
        features = nn.functional.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)

        # Classify
        logits = self.classifier(features)

        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features without classification.

        Args:
            x: Input tensor of shape (N, 3, H, W).

        Returns:
            Feature tensor of shape (N, 1280).
        """
        features = self.backbone(x)
        features = nn.functional.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)
        return features


class CBAM(nn.Module):
    """Convolutional Block Attention Module.

    This attention module applies both channel and spatial attention
    to improve feature representation.

    Reference: CBAM: Convolutional Block Attention Module (ECCV 2018)
    """

    def __init__(self, channels: int, reduction_ratio: int = 16) -> None:
        """Initialize CBAM.

        Args:
            channels: Number of input channels.
            reduction_ratio: Channel reduction ratio for the MLP.
        """
        super().__init__()

        # Channel attention
        self.channel_attention = ChannelAttention(channels, reduction_ratio)

        # Spatial attention
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (N, C, H, W).

        Returns:
            Attended tensor of shape (N, C, H, W).
        """
        # Apply channel attention
        x = self.channel_attention(x)

        # Apply spatial attention
        x = self.spatial_attention(x)

        return x


class ChannelAttention(nn.Module):
    """Channel attention module."""

    def __init__(self, channels: int, reduction_ratio: int = 16) -> None:
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        reduced_channels = max(1, channels // reduction_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels, bias=False),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        b, c, _, _ = x.size()

        # Average pooling branch
        avg_out = self.mlp(self.avg_pool(x).view(b, c))

        # Max pooling branch
        max_out = self.mlp(self.max_pool(x).view(b, c))

        # Combine and apply attention
        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)

        return x * attention


class SpatialAttention(nn.Module):
    """Spatial attention module."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Compute average and max along channel dimension
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # Concatenate and apply convolution
        combined = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(combined))

        return x * attention


class MobileNetV2_CBAM(nn.Module):
    """MobileNetV2 with Convolutional Block Attention Module.

    This model enhances MobileNetV2 with attention mechanisms for
    improved feature representation.

    Attributes:
        backbone: MobileNetV2 feature extractor with CBAM.
        classifier: Custom classification head.
        num_classes: Number of output classes.

    Example:
        >>> model = MobileNetV2_CBAM(num_classes=19, pretrained=True)
        >>> x = torch.randn(1, 3, 224, 224)
        >>> output = model(x)
        >>> print(output.shape)
        torch.Size([1, 19])
    """

    def __init__(
        self,
        num_classes: int = 19,
        pretrained: bool = True,
        dropout_rate: float = 0.2,
        attention_position: str = "late",
    ) -> None:
        """Initialize MobileNetV2 with CBAM.

        Args:
            num_classes: Number of output classes.
            pretrained: Whether to use pretrained weights.
            dropout_rate: Dropout rate in classifier head.
            attention_position: Where to apply attention ('early', 'late', 'all').
        """
        super().__init__()

        self.num_classes = num_classes

        # Load pretrained MobileNetV2
        backbone = _load_backbone(pretrained)

        # Get feature layers
        self.backbone = backbone.features

        # Add CBAM attention modules
        self.attention_position = attention_position

        # CBAM after specific bottleneck blocks
        # MobileNetV2 has 19 blocks (0-18)
        if attention_position == "late":
            # MobileNetV2 feature-layer outputs are 160, 160, 160, 320, 1280
            # for layers 14 through 18 respectively.
            self.cbam_blocks = nn.ModuleList([
                CBAM(160) for _ in range(3)
            ] + [CBAM(320), CBAM(1280)])
            self.cbam_indices = [14, 15, 16, 17, 18]
        elif attention_position == "early":
            # Add attention after early blocks
            self.cbam_blocks = nn.ModuleList([
                CBAM(24), CBAM(24), CBAM(32), CBAM(32), CBAM(32)
            ])
            self.cbam_indices = [3, 4, 5, 6, 7]
        else:
            # No attention
            self.cbam_blocks = nn.ModuleList()
            self.cbam_indices = []

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize classifier weights."""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with attention."""
        # Process through backbone with attention
        cbam_idx = 0
        for i, layer in enumerate(self.backbone):
            x = layer(x)

            # Apply CBAM at specified positions
            if i in self.cbam_indices and cbam_idx < len(self.cbam_blocks):
                x = self.cbam_blocks[cbam_idx](x)
                cbam_idx += 1

        # Global average pooling
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)

        # Classify
        x = self.classifier(x)

        return x

    def freeze_backbone(self) -> None:
        """Freeze backbone weights."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone weights."""
        for param in self.backbone.parameters():
            param.requires_grad = True
