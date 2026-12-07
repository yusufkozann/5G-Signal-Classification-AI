"""Typed configuration loader for RF AMC experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List
import yaml


@dataclass(frozen=True)
class DatasetConfig:
    path: str = "data/raw/RML2016.10a_dict.pkl"
    normalize: bool = True
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    def validate(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not (0.999 <= total <= 1.001):
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f} "
                f"({self.train_ratio}, {self.val_ratio}, {self.test_ratio})."
            )
        if min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0.0:
            raise ValueError("All split ratios must be strictly positive.")


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "iq_conv1d"
    dropout_rate: float = 0.4
    dense_units: int = 256

    def validate(self) -> None:
        valid = {"iq_conv1d", "iq_conv2d"}
        if self.architecture not in valid:
            raise ValueError(f"Unsupported architecture '{self.architecture}'. Choose from {sorted(valid)}.")
        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError(f"dropout_rate must be in [0, 1), got {self.dropout_rate}.")
        if self.dense_units <= 0:
            raise ValueError(f"dense_units must be positive, got {self.dense_units}.")


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 512
    epochs: int = 50
    learning_rate: float = 1e-3
    early_stopping_patience: int = 8
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-5


@dataclass(frozen=True)
class OutputConfig:
    dir: str = "outputs"
    model_filename: str = "best_amc_model.keras"
    confusion_matrix_snrs: List[int] = field(default_factory=lambda: [0, 10, 18])


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        self.dataset.validate()
        self.model.validate()


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """Load experiment configuration from YAML or return validated defaults."""
    if path is None:
        cfg = ExperimentConfig()
        cfg.validate()
        return cfg

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    cfg = ExperimentConfig(
        dataset=DatasetConfig(**raw.get("dataset", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
        output=OutputConfig(**raw.get("output", {})),
    )
    cfg.validate()
    return cfg
