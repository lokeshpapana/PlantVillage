"""Training utilities for PyTorch models.

This module provides a Trainer class for training neural network models
with support for early stopping, checkpointing, and logging.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from ..utils.memory import get_peak_memory
from ..utils.paths import get_checkpoints_dir


class EarlyStopping:
    """Early stopping handler to stop training when validation metric stops improving."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "max",
    ) -> None:
        """Initialize early stopping.

        Args:
            patience: Number of epochs to wait before stopping.
            min_delta: Minimum change to qualify as an improvement.
            mode: 'max' for metrics to maximize (accuracy), 'min' to minimize (loss).
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score: Optional[float] = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        """Check if training should stop.

        Args:
            score: Current validation score.

        Returns:
            True if training should stop.
        """
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


class Trainer:
    """Trainer class for PyTorch models.

    This class handles the training loop, validation, early stopping,
    and checkpoint management.

    Example:
        >>> trainer = Trainer(model, optimizer, criterion, device='cuda')
        >>> history = trainer.train(train_loader, val_loader, epochs=30)
        >>> print(f"Best validation accuracy: {trainer.best_val_metric:.4f}")
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: str | torch.device = "cpu",
        scheduler: Optional[LRScheduler] = None,
        early_stop_patience: int = 5,
        checkpoint_dir: Optional[Path] = None,
        model_name: str = "model",
    ) -> None:
        """Initialize the trainer.

        Args:
            model: PyTorch model to train.
            optimizer: Optimizer instance.
            criterion: Loss function.
            device: Device to train on ('cpu', 'cuda', 'mps').
            scheduler: Optional learning rate scheduler.
            early_stop_patience: Patience for early stopping.
            checkpoint_dir: Directory for saving checkpoints.
            model_name: Name for checkpoint files.
        """
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)
        self.scheduler = scheduler
        self.model_name = model_name

        # Checkpoint directory
        if checkpoint_dir is None:
            checkpoint_dir = get_checkpoints_dir(model_name)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Early stopping
        self.early_stopping = EarlyStopping(patience=early_stop_patience, mode="max")

        # Training state
        self.current_epoch = 0
        self.best_val_metric = 0.0
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": [],
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        max_time_minutes: Optional[float] = None,
        log_interval: int = 10,
    ) -> dict[str, list[float]]:
        """Train the model.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            epochs: Maximum number of epochs.
            max_time_minutes: Optional maximum training time in minutes.
            log_interval: Steps between logging.

        Returns:
            Training history dictionary.
        """
        start_time = time.time()
        self.model.to(self.device)

        print(f"Starting training on {self.device}")
        print(f"Model: {self.model_name}")
        print(f"Epochs: {epochs}")

        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch

            # Check time limit
            if max_time_minutes is not None:
                elapsed = (time.time() - start_time) / 60
                if elapsed >= max_time_minutes:
                    print(f"Time limit reached ({max_time_minutes} minutes)")
                    break

            # Training phase
            train_loss, train_acc = self._train_epoch(train_loader, epoch, log_interval)

            # Validation phase
            val_loss, val_acc = self._validate(val_loader)

            # Update history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["lr"].append(self.optimizer.param_groups[0]["lr"])

            # Print epoch summary
            print(
                f"Epoch {epoch + 1}/{epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )

            # Save best checkpoint
            if val_acc > self.best_val_metric:
                self.best_val_metric = val_acc
                self.save_checkpoint(epoch, val_acc, is_best=True)

            # Save latest checkpoint
            self.save_checkpoint(epoch, val_acc, is_best=False)

            # Learning rate scheduling
            if self.scheduler is not None:
                self.scheduler.step()

            # Early stopping
            if self.early_stopping(val_acc):
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break

        # Training complete
        elapsed = time.time() - start_time
        peak_memory = get_peak_memory()
        print(f"\nTraining complete in {elapsed:.1f}s")
        print(f"Peak memory: {peak_memory:.1f} MB")
        print(f"Best validation accuracy: {self.best_val_metric:.4f}")

        return self.history

    def _train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        log_interval: int,
    ) -> tuple[float, float]:
        """Train for one epoch.

        Args:
            train_loader: Training data loader.
            epoch: Current epoch number.
            log_interval: Steps between logging.

        Returns:
            Tuple of (average loss, accuracy).
        """
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Statistics
            total_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # Logging
            if (batch_idx + 1) % log_interval == 0:
                print(
                    f"  Batch {batch_idx + 1}/{len(train_loader)} - "
                    f"Loss: {loss.item():.4f}, Acc: {100.0 * correct / total:.2f}%"
                )

        avg_loss = total_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> tuple[float, float]:
        """Validate the model.

        Args:
            val_loader: Validation data loader.

        Returns:
            Tuple of (average loss, accuracy).
        """
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        for data, target in val_loader:
            data, target = data.to(self.device), target.to(self.device)

            output = self.model(data)
            loss = self.criterion(output, target)

            total_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        avg_loss = total_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    def save_checkpoint(
        self,
        epoch: int,
        val_metric: float,
        is_best: bool = False,
    ) -> Path:
        """Save a checkpoint.

        Args:
            epoch: Current epoch.
            val_metric: Validation metric value.
            is_best: Whether this is the best checkpoint so far.

        Returns:
            Path to saved checkpoint.
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_metric": val_metric,
            "best_val_metric": self.best_val_metric,
            "history": self.history,
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        if is_best:
            path = self.checkpoint_dir / "best_model.pth"
        else:
            path = self.checkpoint_dir / "latest_model.pth"

        torch.save(checkpoint, path)
        return path

    def load_checkpoint(
        self,
        checkpoint_path: Optional[Path] = None,
        load_best: bool = False,
    ) -> None:
        """Load a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
            load_best: If True, load the best checkpoint instead of latest.
        """
        if checkpoint_path is None:
            if load_best:
                checkpoint_path = self.checkpoint_dir / "best_model.pth"
            else:
                checkpoint_path = self.checkpoint_dir / "latest_model.pth"

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.current_epoch = checkpoint["epoch"] + 1
        self.best_val_metric = checkpoint.get("best_val_metric", 0.0)
        self.history = checkpoint.get("history", self.history)

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

    def save_history(self, path: Optional[Path] = None) -> Path:
        """Save training history to JSON.

        Args:
            path: Optional output path.

        Returns:
            Path to saved history file.
        """
        if path is None:
            path = self.checkpoint_dir / "training_history.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

        return path
