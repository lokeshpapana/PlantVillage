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
    image_size: int = 128
    num_classes: int = 19
    batch_size: int = 32
    num_workers: int = 0


@dataclass
class TrainingSettings:
    """Training hyperparameters."""
    seed: int = 22
    max_epochs: int = 30
    wall_limit_minutes: int = 30
    early_stop_patience: int = 5
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    optimizer: str = "adam"


@dataclass
class ModelConfig:
    """Single model configuration."""
    name: str
    type: str
    cap: int
    attention: bool = False
    n_estimators: Optional[int] = None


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


@dataclass
class EvaluationSettings:
    """Evaluation configuration."""
    bootstrap_draws: int = 1000
    confidence_level: float = 0.95
    recall_threshold: float = 0.70


@dataclass
class OutputSettings:
    """Output paths and settings."""
    results_dir: str = "results"
    reports_dir: str = "reports"
    dashboard_port: int = 8501


class Config:
    """Main configuration class."""
    
    def __init__(self, config_file: Optional[Path] = None):
        """Initialize configuration from file or defaults."""
        self.data = DataSettings()
        self.training = TrainingSettings()
        self.models = ModelSettings()
        self.evaluation = EvaluationSettings()
        self.output = OutputSettings()
        
        if config_file and config_file.exists():
            self.load_from_yaml(config_file)
        
        # Override with environment variables
        self._load_from_env()
    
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
