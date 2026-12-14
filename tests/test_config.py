"""Tests for the configuration module."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    Config,
    DataSettings,
    TrainingSettings,
    ModelSettings,
    EvaluationSettings,
    OutputSettings,
    ModelConfig,
    load_config,
)


class TestDataSettings:
    """Tests for DataSettings."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        settings = DataSettings()
        assert settings.image_size == (224, 224)
        assert settings.num_classes == 19

    def test_custom_values(self) -> None:
        """Test custom configuration values."""
        settings = DataSettings(
            image_size=(128, 128),
            num_classes=10,
        )
        assert settings.image_size == (128, 128)
        assert settings.num_classes == 10

    def test_num_classes_validation(self) -> None:
        """Test num_classes validation."""
        # Valid range
        DataSettings(num_classes=1)
        DataSettings(num_classes=50)

        # Invalid range
        with pytest.raises(ValueError):
            DataSettings(num_classes=0)

        with pytest.raises(ValueError):
            DataSettings(num_classes=100)


class TestTrainingSettings:
    """Tests for TrainingSettings."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        settings = TrainingSettings()
        assert settings.seed == 42
        assert settings.max_epochs == 30
        assert settings.batch_size == 32
        assert settings.learning_rate == 0.001

    def test_custom_values(self) -> None:
        """Test custom configuration values."""
        settings = TrainingSettings(
            seed=123,
            max_epochs=50,
            batch_size=64,
            learning_rate=0.0001,
        )
        assert settings.seed == 123
        assert settings.max_epochs == 50
        assert settings.batch_size == 64
        assert settings.learning_rate == 0.0001

    def test_validation(self) -> None:
        """Test validation of training settings."""
        # Invalid seed
        with pytest.raises(ValueError):
            TrainingSettings(seed=-1)

        # Invalid epochs
        with pytest.raises(ValueError):
            TrainingSettings(max_epochs=0)

        # Invalid learning rate
        with pytest.raises(ValueError):
            TrainingSettings(learning_rate=0)


class TestModelConfig:
    """Tests for ModelConfig."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        config = ModelConfig(name="test_model")
        assert config.name == "test_model"
        assert config.type == "mobilenetv2"
        assert config.cap == 50
        assert config.attention is False
        assert config.enabled is True

    def test_custom_values(self) -> None:
        """Test custom configuration values."""
        config = ModelConfig(
            name="cbam_model",
            type="mobilenetv2",
            cap=25,
            attention=True,
            enabled=False,
        )
        assert config.name == "cbam_model"
        assert config.attention is True
        assert config.enabled is False

    def test_invalid_type(self) -> None:
        """Test validation of model type."""
        with pytest.raises(ValueError):
            ModelConfig(name="test", type="invalid_model")


class TestModelSettings:
    """Tests for ModelSettings."""

    def test_default_models(self) -> None:
        """Test default model configurations."""
        settings = ModelSettings()
        assert len(settings.models) == 6

    def test_get_model(self) -> None:
        """Test getting a model by name."""
        settings = ModelSettings()
        model = settings.get_model("reference_cap50")
        assert model is not None
        assert model.name == "reference_cap50"

    def test_get_nonexistent_model(self) -> None:
        """Test getting a nonexistent model."""
        settings = ModelSettings()
        model = settings.get_model("nonexistent")
        assert model is None

    def test_get_enabled_models(self) -> None:
        """Test getting enabled models."""
        settings = ModelSettings()
        enabled = settings.get_enabled_models()
        assert len(enabled) == 6  # All enabled by default


class TestEvaluationSettings:
    """Tests for EvaluationSettings."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        settings = EvaluationSettings()
        assert settings.bootstrap_draws == 1000
        assert settings.confidence_level == 0.95
        assert settings.recall_threshold == 0.70

    def test_validation(self) -> None:
        """Test validation of evaluation settings."""
        # Invalid confidence level
        with pytest.raises(ValueError):
            EvaluationSettings(confidence_level=0.0)

        with pytest.raises(ValueError):
            EvaluationSettings(confidence_level=1.0)


class TestConfig:
    """Tests for the main Config class."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = Config()
        assert config.data.num_classes == 19
        assert config.training.seed == 42
        assert len(config.models.models) == 6

    def test_from_dict(self, mock_config_dict: dict) -> None:
        """Test creating config from dictionary."""
        config = Config.model_validate(mock_config_dict)
        assert config.data.image_size == (224, 224)
        assert config.training.max_epochs == 2

    def test_ensure_directories(self, tmp_path: Path) -> None:
        """Test directory creation."""
        config = Config(
            output=OutputSettings(
                results_dir=tmp_path / "results",
                reports_dir=tmp_path / "reports",
            )
        )
        config.ensure_directories()

        assert (tmp_path / "results").exists()
        assert (tmp_path / "reports").exists()


class TestLoadConfig:
    """Tests for the load_config function."""

    def test_load_nonexistent_file(self, tmp_path: Path) -> None:
        """Test loading a nonexistent config file."""
        config = load_config(tmp_path / "nonexistent.yaml")
        assert isinstance(config, Config)

    def test_load_from_yaml(self, tmp_path: Path) -> None:
        """Test loading config from YAML file."""
        import yaml

        config_data = {
            "training": {
                "seed": 123,
                "max_epochs": 10,
            }
        }

        config_path = tmp_path / "test_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        config = load_config(config_path)
        assert config.training.seed == 123
        assert config.training.max_epochs == 10
