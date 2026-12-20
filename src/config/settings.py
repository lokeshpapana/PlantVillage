"""Configuration management for PlantVillage Classifier."""
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field
import yaml
import os


@dataclass
class DataSettings:
    """Data-related configuration."""
    data_root: str = "PlantVillage-Dataset"
    split_csv: str = "Team15_B3_Week1_Week2_Submission/T15_B3_cap50.csv"
    image_size: tuple[int, int] = (224, 224)
    num_classes: int = 19
    batch_size: int = 32
    num_workers: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.image_size, int):
            self.image_size = (self.image_size, self.image_size)
        else:
            self.image_size = tuple(self.image_size)
        if len(self.image_size) != 2 or not 1 <= self.num_classes <= 50:
            raise ValueError("invalid data settings")


@dataclass
class TrainingSettings:
    """Training hyperparameters."""
    seed: int = 42
    max_epochs: int = 30
    wall_limit_minutes: int = 30
    early_stop_patience: int = 5
    learning_rate: float = 0.001
    batch_size: int = 32
    weight_decay: float = 0.0
    optimizer: str = "adam"

    def __post_init__(self) -> None:
        if self.seed < 0 or self.max_epochs <= 0 or self.batch_size <= 0 or self.learning_rate <= 0:
            raise ValueError("training values must be positive")


@dataclass
class ModelConfig:
    """Single model configuration."""
    name: str
    type: str = "mobilenetv2"
    cap: int = 50
    attention: bool = False
    n_estimators: Optional[int] = None
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.type not in {"mobilenetv2", "profile_cnn", "random_forest", "rf_baseline"}:
            raise ValueError("invalid model type")


@dataclass
class ModelSettings:
    """Model configurations."""
    models: List[ModelConfig] = field(default_factory=lambda: [
        ModelConfig(name="reference_cap50", type="mobilenetv2", cap=50, attention=False),
        ModelConfig(name="image_cap10", type="mobilenetv2", cap=10, attention=False),
        ModelConfig(name="image_cap25", type="mobilenetv2", cap=25, attention=False),
        ModelConfig(name="image_cap50_cbam", type="mobilenetv2", cap=50, attention=True),
        ModelConfig(name="profile_cnn", type="profile_cnn", cap=50),
        ModelConfig(name="hsv_lbp_rf_baseline", type="random_forest", cap=50, n_estimators=200),
    ])

    def get_model(self, name: str) -> Optional[ModelConfig]:
        return next((model for model in self.models if model.name == name), None)

    def get_enabled_models(self) -> List[ModelConfig]:
        return [model for model in self.models if model.enabled]


@dataclass
class EvaluationSettings:
    """Evaluation configuration."""
    bootstrap_draws: int = 1000
    confidence_level: float = 0.95
    recall_threshold: float = 0.70

    def __post_init__(self) -> None:
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1")


@dataclass
class OutputSettings:
    """Output paths and settings."""
    results_dir: str = "results"
    reports_dir: str = "reports"
    dashboard_port: int = 8501


class Config:
    """Main configuration class."""
    
    def __init__(self, config_file: Optional[Path] = None, **sections):
        """Initialize configuration from file or defaults."""
        self.data = DataSettings()
        self.training = TrainingSettings()
        self.models = ModelSettings()
        self.evaluation = EvaluationSettings()
        self.output = OutputSettings()

        classes = {"data": DataSettings, "training": TrainingSettings, "models": ModelSettings, "evaluation": EvaluationSettings, "output": OutputSettings}
        for name, value in sections.items():
            if name in classes:
                setattr(self, name, value if isinstance(value, classes[name]) else classes[name](**value))
        
        if config_file and config_file.exists():
            self.load_from_yaml(config_file)
        
        # Override with environment variables
        self._load_from_env()

    @classmethod
    def model_validate(cls, data: dict) -> "Config":
        return cls(**{key: value for key, value in data.items() if key in {"data", "training", "models", "evaluation", "output"}})
    
    def load_from_yaml(self, config_file: Path):
        """Load configuration from YAML file."""
        with open(config_file, 'r') as f:
            config_data = yaml.safe_load(f)
        
        if 'data' in config_data:
            for key, value in config_data['data'].items():
                if hasattr(self.data, key):
                    setattr(self.data, key, value)
        
        if 'training' in config_data:
            for key, value in config_data['training'].items():
                if hasattr(self.training, key):
                    setattr(self.training, key, value)
        
        if 'evaluation' in config_data:
            for key, value in config_data['evaluation'].items():
                if hasattr(self.evaluation, key):
                    setattr(self.evaluation, key, value)
        
        if 'output' in config_data:
            for key, value in config_data['output'].items():
                if hasattr(self.output, key):
                    setattr(self.output, key, value)
    
    def _load_from_env(self):
        """Override settings from environment variables."""
        if os.getenv('DATA_ROOT'):
            self.data.data_root = os.getenv('DATA_ROOT')
        if os.getenv('RESULTS_DIR'):
            self.output.results_dir = os.getenv('RESULTS_DIR')
    
    def save_to_yaml(self, output_file: Path):
        """Save current configuration to YAML file."""
        config_dict = {
            'data': self.data.__dict__,
            'training': self.training.__dict__,
            'evaluation': self.evaluation.__dict__,
            'output': self.output.__dict__,
        }
        with open(output_file, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)

    def ensure_directories(self) -> None:
        """Create the configured output directories if they do not exist."""
        Path(self.output.results_dir).mkdir(parents=True, exist_ok=True)
        Path(self.output.reports_dir).mkdir(parents=True, exist_ok=True)


def load_config(config_file: Path) -> Config:
    return Config(config_file if config_file.exists() else None)
