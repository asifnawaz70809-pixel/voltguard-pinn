"""Centralized configuration, physical constants, logging, and determinism controls."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application and physics hyperparameters validated via Pydantic."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = Field(default="production")
    log_level: str = Field(default="INFO")
    random_seed: int = Field(default=42)

    data_dir: Path = Field(default=Path("data/raw"))
    artifacts_dir: Path = Field(default=Path("artifacts"))

    # Electrochemical & BMS physical parameters (NASA 18650 Li-ion cells = 2.0 Ah nominal)
    nominal_capacity_ah: float = Field(default=2.0, gt=0.0)
    eol_soh_threshold: float = Field(default=0.70, gt=0.5, lt=0.95)
    sequence_length: int = Field(default=16, ge=4, le=64)

    # Universal Gas Constant (J / (mol * K)) & Activation Energy for SEI growth (J / mol)
    gas_constant_r: float = Field(default=8.314462618)
    activation_energy_ea: float = Field(default=31500.0)
    reference_temp_k: float = Field(default=298.15)  # 25 °C

    # Training settings
    batch_size: int = Field(default=32, ge=4)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    epochs: int = Field(default=80, ge=5)
    device: str = Field(default="auto")

    # Cross-battery split (Strict zero-leakage protocol)
    train_batteries: tuple[str, ...] = ("B0005", "B0006", "B0007")
    test_battery: str = "B0018"

    @property
    def models_dir(self) -> Path:
        path = self.artifacts_dir / "models"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def reports_dir(self) -> Path:
        path = self.artifacts_dir / "reports"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolve_device(self) -> torch.device:
        if self.device != "auto":
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure structured engineering logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("voltguard")


def seed_everything(seed: int = 42) -> None:
    """Enforce deterministic execution across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


settings = Settings()
logger = setup_logging(settings.log_level)