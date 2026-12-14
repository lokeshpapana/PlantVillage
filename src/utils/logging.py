"""Logging utilities for experiment tracking."""
import logging
import json
import csv
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Set up a logger with consistent formatting.
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


class ExperimentLogger:
    """Log experiment results to multiple formats."""
    
    def __init__(self, results_dir: Path):
        """
        Initialize experiment logger.
        
        Args:
            results_dir: Directory to save logs
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger('ExperimentLogger')
    
    def log_metrics(self, experiment_id: str, metrics: Dict[str, Any]):
        """
        Log metrics to JSON file.
        
        Args:
            experiment_id: Unique experiment identifier
            metrics: Dictionary of metrics to log
        """
        output_file = self.results_dir / f"{experiment_id}_metrics.json"
        
        # Add timestamp
        metrics['timestamp'] = datetime.now().isoformat()
        metrics['experiment_id'] = experiment_id
        
        with open(output_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        self.logger.info(f"Metrics saved to {output_file}")
    
    def log_to_csv(self, csv_file: str, row: Dict[str, Any], headers: Optional[list] = None):
        """
        Append row to CSV file.
        
        Args:
            csv_file: CSV filename (relative to results_dir)
            row: Dictionary with row data
            headers: Optional list of column headers
        """
        csv_path = self.results_dir / csv_file
        file_exists = csv_path.exists()
        
        # Determine headers
        if headers is None:
            headers = list(row.keys())
        
        with open(csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            
            # Write header if new file
            if not file_exists:
                writer.writeheader()
            
            writer.writerow(row)
        
        self.logger.info(f"Row appended to {csv_path}")
    
    def save_model_card(self, model_name: str, card_data: Dict[str, Any]):
        """
        Save model card with metadata.
        
        Args:
            model_name: Model identifier
            card_data: Model card information
        """
        card_file = self.results_dir / f"{model_name}_model_card.json"
        
        card_data['model_name'] = model_name
        card_data['created_at'] = datetime.now().isoformat()
        
        with open(card_file, 'w') as f:
            json.dump(card_data, f, indent=2)
        
        self.logger.info(f"Model card saved to {card_file}")
