"""Hybrid 1D-CNN + GRU + Temporal Attention PINN with Electrochemical Loss & Baseline GRU."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import settings


class TemporalAttention(nn.Module):
    """Learns attention weights across historical battery cycles in the input window."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, seq_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.proj(seq_out)  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # (B, T, 1)
        context = torch.sum(seq_out * weights, dim=1)  # (B, H)
        return context, weights.squeeze(-1)


class VoltGuardPINN(nn.Module):
    """
    Hybrid Physics-Informed Neural Network for Battery SoH, Uncertainty, and RUL Prediction.
    Architecture: Input (B, T, F) -> 1D-CNN -> GRU -> Temporal Attention -> Multi-Head Regressor.
    """

    def __init__(
        self,
        num_features: int,
        cnn_channels: int = 32,
        gru_hidden: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_features = num_features

        self.conv1 = nn.Conv1d(
            in_channels=num_features,
            out_channels=cnn_channels,
            kernel_size=3,
            padding=1,
        )
        self.bn1 = nn.BatchNorm1d(cnn_channels)
        self.conv2 = nn.Conv1d(
            in_channels=cnn_channels,
            out_channels=cnn_channels,
            kernel_size=3,
            padding=1,
        )
        self.bn2 = nn.BatchNorm1d(cnn_channels)

        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.attention = TemporalAttention(gru_hidden)

        fusion_dim = gru_hidden + num_features

        self.shared_mlp = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.SiLU(),
        )

        self.soh_head = nn.Linear(32, 1)
        self.logvar_head = nn.Linear(32, 1)
        self.rul_head = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_perm = x.transpose(1, 2)
        h = F.silu(self.bn1(self.conv1(x_perm)))
        h = F.silu(self.bn2(self.conv2(h)))

        h_seq = h.transpose(1, 2)
        gru_out, _ = self.gru(h_seq)
        context, _ = self.attention(gru_out)

        latest_step = x[:, -1, :]
        fused = torch.cat([context, latest_step], dim=-1)
        emb = self.shared_mlp(fused)

        soh_pred = self.soh_head(emb)
        soh_std = 0.002 + 0.148 * torch.sigmoid(self.logvar_head(emb))
        rul_pred = F.softplus(self.rul_head(emb))

        return soh_pred, soh_std, rul_pred


class PhysicsInformedBatteryLoss(nn.Module):
    """
    Composite Electrochemical & Thermodynamic Loss:
    1. Heteroscedastic Gaussian NLL + Huber Loss on SoH & RUL
    2. Arrhenius Thermal Degradation Consistency (high thermal stress -> steeper SoH drop)
    3. Temporal Monotonicity Regularizer (prevents unphysical spontaneous SoH surges)
    4. Physical Boundary & End-of-Life Coupling (0 <= SoH <= 1.05; SoH <= EOL => RUL -> 0)
    """

    def __init__(
        self,
        eol_threshold: float = settings.eol_soh_threshold,
        lambda_arrhenius: float = 0.15,
        lambda_monotonic: float = 0.20,
        lambda_boundary: float = 0.25,
        lambda_rul: float = 0.02,
    ) -> None:
        super().__init__()
        self.eol_threshold = eol_threshold
        self.lambda_arrhenius = lambda_arrhenius
        self.lambda_monotonic = lambda_monotonic
        self.lambda_boundary = lambda_boundary
        self.lambda_rul = lambda_rul

    def forward(
        self,
        soh_pred: torch.Tensor,
        soh_std: torch.Tensor,
        rul_pred: torch.Tensor,
        soh_true: torch.Tensor,
        rul_true: torch.Tensor,
        raw_seq: torch.Tensor,
        prev_soh_pred: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        soh_true = soh_true.view(-1, 1)
        rul_true = rul_true.view(-1, 1)

        huber_soh = F.huber_loss(soh_pred, soh_true, delta=0.02)
        var = soh_std.pow(2)
        nll_soh = 0.5 * torch.mean(torch.log(var) + ((soh_true - soh_pred).pow(2) / var))
        rul_loss = F.huber_loss(rul_pred, rul_true, delta=10.0)
        data_loss = huber_soh + 0.05 * nll_soh + self.lambda_rul * rul_loss

        upper_violation = F.relu(soh_pred - 1.05).pow(2).mean()
        lower_violation = F.relu(-soh_pred).pow(2).mean()

        eol_mask = (soh_pred <= self.eol_threshold).float()
        eol_rul_violation = (eol_mask * F.relu(rul_pred - 2.0)).pow(2).mean()
        boundary_loss = upper_violation + lower_violation + 0.01 * eol_rul_violation

        arrhenius_stress = raw_seq[:, -1, 11:12]
        expected_min_fade = 0.015 * torch.clamp(arrhenius_stress, min=0.0, max=5.0)
        actual_fade = 1.0 - soh_pred
        arrhenius_loss = F.relu(expected_min_fade - actual_fade).pow(2).mean()

        if prev_soh_pred is not None:
            unphysical_gain = F.relu((soh_pred - prev_soh_pred) - 0.008)
            monotonic_loss = unphysical_gain.pow(2).mean()
        else:
            monotonic_loss = torch.tensor(0.0, device=soh_pred.device)

        total_loss = (
            data_loss
            + self.lambda_boundary * boundary_loss
            + self.lambda_arrhenius * arrhenius_loss
            + self.lambda_monotonic * monotonic_loss
        )

        metrics = {
            "total": float(total_loss.detach().cpu()),
            "data": float(data_loss.detach().cpu()),
            "boundary": float(boundary_loss.detach().cpu()),
            "arrhenius": float(arrhenius_loss.detach().cpu()),
            "monotonic": float(monotonic_loss.detach().cpu()),
        }
        return total_loss, metrics


class BaselineGRUModel(nn.Module):
    """Pure data-driven GRU baseline (no CNN, no physics loss) for rigorous benchmarking."""

    def __init__(self, num_features: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.15,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.gru(x)
        preds = self.head(out[:, -1, :])
        soh_pred = preds[:, 0:1]
        rul_pred = F.softplus(preds[:, 1:2])
        return soh_pred, rul_pred