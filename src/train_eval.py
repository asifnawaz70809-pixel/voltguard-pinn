"""Cross-battery training, baseline comparison, stress testing, and artifact persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import logger, seed_everything, settings
from src.data_loader import NASABatteryDataLoader
from src.physics_features import (
    FEATURE_COLUMNS,
    ElectrochemicalFeatureExtractor,
    build_sequence_dataset,
)
from src.pinn_model import BaselineGRUModel, PhysicsInformedBatteryLoss, VoltGuardPINN


@dataclass
class EvaluationReport:
    """Structured metrics for a model under a specific test regime."""

    model_name: str
    regime: str
    soh_mae: float
    soh_rmse: float
    soh_mape_pct: float
    soh_r2: float
    rul_mae: float
    rul_rmse: float


def compute_regression_metrics(
    model_name: str,
    regime: str,
    soh_true: np.ndarray,
    soh_pred: np.ndarray,
    rul_true: np.ndarray,
    rul_pred: np.ndarray,
) -> EvaluationReport:
    """Compute MAE, RMSE, MAPE (%), and R² on unseen battery predictions."""
    soh_true = soh_true.reshape(-1)
    soh_pred = soh_pred.reshape(-1)
    rul_true = rul_true.reshape(-1)
    rul_pred = rul_pred.reshape(-1)

    return EvaluationReport(
        model_name=model_name,
        regime=regime,
        soh_mae=float(mean_absolute_error(soh_true, soh_pred)),
        soh_rmse=float(root_mean_squared_error(soh_true, soh_pred)),
        soh_mape_pct=float(mean_absolute_percentage_error(soh_true, soh_pred) * 100.0),
        soh_r2=float(r2_score(soh_true, soh_pred)),
        rul_mae=float(mean_absolute_error(rul_true, rul_pred)),
        rul_rmse=float(root_mean_squared_error(rul_true, rul_pred)),
    )


def apply_thermal_and_sensor_stress(
    x_raw_test: np.ndarray,
    noise_ratio: float = 0.10,
    temp_boost_c: float = 15.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate extreme real-world operating stress on unseen battery telemetry:
    - +15°C ambient/cell temperature surge + amplified Arrhenius thermal stress
    - 10% Gaussian sensor noise across voltage, current, ICA, and impedance channels
    """
    rng = np.random.default_rng(seed)
    stressed = x_raw_test.copy()

    feature_std = np.std(stressed[:, :, 1:], axis=(0, 1), keepdims=True) + 1e-6
    noise = rng.normal(0.0, noise_ratio, size=stressed[:, :, 1:].shape).astype(np.float32) * feature_std
    stressed[:, :, 1:] += noise

    stressed[:, :, 9] += temp_boost_c
    stressed[:, :, 11] *= 1.85
    stressed[:, :, 12] *= 1.45
    return stressed


def prepare_cross_battery_data() -> Dict[str, object]:
    """Load all batteries, extract physics features, and split strictly by battery ID."""
    loader = NASABatteryDataLoader()
    extractor = ElectrochemicalFeatureExtractor()

    all_ids = list(settings.train_batteries) + [settings.test_battery]
    raw_data = loader.load_all_batteries(all_ids)

    dfs: List[pd.DataFrame] = []
    for bid in all_ids:
        df_b = extractor.extract_battery_features(raw_data[bid])
        dfs.append(df_b)
    full_df = pd.concat(dfs, ignore_index=True)

    train_df = full_df[full_df["battery_id"].isin(settings.train_batteries)].copy()
    test_df = full_df[full_df["battery_id"] == settings.test_battery].copy()

    x_train_raw, y_train_soh, y_train_rul, meta_train = build_sequence_dataset(train_df)
    x_test_raw, y_test_soh, y_test_rul, meta_test = build_sequence_dataset(test_df)

    n_train, seq_len, n_feat = x_train_raw.shape
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_raw.reshape(-1, n_feat)).reshape(n_train, seq_len, n_feat)

    n_test = x_test_raw.shape[0]
    x_test_scaled = scaler.transform(x_test_raw.reshape(-1, n_feat)).reshape(n_test, seq_len, n_feat)

    return {
        "full_df": full_df,
        "scaler": scaler,
        "x_train_raw": x_train_raw,
        "x_train_scaled": x_train_scaled,
        "y_train_soh": y_train_soh,
        "y_train_rul": y_train_rul,
        "meta_train": meta_train,
        "x_test_raw": x_test_raw,
        "x_test_scaled": x_test_scaled,
        "y_test_soh": y_test_soh,
        "y_test_rul": y_test_rul,
        "meta_test": meta_test,
    }


def train_pinn(
    x_train_scaled: np.ndarray,
    x_train_raw: np.ndarray,
    y_train_soh: np.ndarray,
    y_train_rul: np.ndarray,
    device: torch.device,
    epochs: int = settings.epochs,
) -> VoltGuardPINN:
    """Train VoltGuardPINN with composite electrochemical + monotonicity physics loss."""
    num_features = x_train_scaled.shape[-1]
    model = VoltGuardPINN(num_features=num_features).to(device)
    criterion = PhysicsInformedBatteryLoss(eol_threshold=settings.eol_soh_threshold)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    dataset = TensorDataset(
        torch.tensor(x_train_scaled, dtype=torch.float32),
        torch.tensor(x_train_raw, dtype=torch.float32),
        torch.tensor(y_train_soh, dtype=torch.float32),
        torch.tensor(y_train_rul, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=False)

    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for x_s, x_r, y_soh, y_rul in loader:
            x_s, x_r = x_s.to(device), x_r.to(device)
            y_soh, y_rul = y_soh.to(device), y_rul.to(device)

            optimizer.zero_grad()
            soh_pred, soh_std, rul_pred = model(x_s)
            prev_soh = soh_pred[:-1].detach() if soh_pred.shape[0] > 1 else None
            curr_slice = slice(1, None) if prev_soh is not None else slice(None)

            loss, _ = criterion(
                soh_pred=soh_pred[curr_slice],
                soh_std=soh_std[curr_slice],
                rul_pred=rul_pred[curr_slice],
                soh_true=y_soh[curr_slice],
                rul_true=y_rul[curr_slice],
                raw_seq=x_r[curr_slice],
                prev_soh_pred=prev_soh,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += float(loss.item()) * x_s.size(0)

        scheduler.step()
        if epoch % 20 == 0 or epoch == 1:
            logger.info("PINN Epoch %03d/%03d | Loss: %.5f", epoch, epochs, epoch_loss / len(dataset))

    return model


def train_baseline_gru(
    x_train_scaled: np.ndarray,
    y_train_soh: np.ndarray,
    y_train_rul: np.ndarray,
    device: torch.device,
    epochs: int = settings.epochs,
) -> BaselineGRUModel:
    """Train pure data-driven Baseline GRU without physics constraints."""
    num_features = x_train_scaled.shape[-1]
    model = BaselineGRUModel(num_features=num_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)

    dataset = TensorDataset(
        torch.tensor(x_train_scaled, dtype=torch.float32),
        torch.tensor(y_train_soh, dtype=torch.float32),
        torch.tensor(y_train_rul, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for x_s, y_soh, y_rul in loader:
            x_s, y_soh, y_rul = x_s.to(device), y_soh.to(device), y_rul.to(device)
            optimizer.zero_grad()
            soh_pred, rul_pred = model(x_s)
            loss = F.mse_loss(soh_pred.squeeze(-1), y_soh) + 0.01 * F.mse_loss(rul_pred.squeeze(-1), y_rul)
            loss.backward()
            optimizer.step()

    return model


@torch.no_grad()
def predict_pinn(model: VoltGuardPINN, x_scaled: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    t_x = torch.tensor(x_scaled, dtype=torch.float32, device=device)
    soh, std, rul = model(t_x)
    return soh.cpu().numpy().reshape(-1), std.cpu().numpy().reshape(-1), rul.cpu().numpy().reshape(-1)


@torch.no_grad()
def predict_baseline(model: BaselineGRUModel, x_scaled: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    t_x = torch.tensor(x_scaled, dtype=torch.float32, device=device)
    soh, rul = model(t_x)
    return soh.cpu().numpy().reshape(-1), rul.cpu().numpy().reshape(-1)


def run_training_and_benchmark(epochs: int = settings.epochs) -> Dict[str, object]:
    """End-to-end training, unseen battery evaluation, stress testing, and artifact saving."""
    seed_everything(settings.random_seed)
    device = settings.resolve_device()
    logger.info("Running VoltGuard PINN pipeline on device: %s", device)

    data = prepare_cross_battery_data()
    scaler: StandardScaler = data["scaler"]  # type: ignore[assignment]
    x_train_scaled: np.ndarray = data["x_train_scaled"]  # type: ignore[assignment]
    x_train_raw: np.ndarray = data["x_train_raw"]  # type: ignore[assignment]
    y_train_soh: np.ndarray = data["y_train_soh"]  # type: ignore[assignment]
    y_train_rul: np.ndarray = data["y_train_rul"]  # type: ignore[assignment]

    x_test_raw: np.ndarray = data["x_test_raw"]  # type: ignore[assignment]
    x_test_scaled: np.ndarray = data["x_test_scaled"]  # type: ignore[assignment]
    y_test_soh: np.ndarray = data["y_test_soh"]  # type: ignore[assignment]
    y_test_rul: np.ndarray = data["y_test_rul"]  # type: ignore[assignment]
    meta_test: pd.DataFrame = data["meta_test"]  # type: ignore[assignment]
    full_df: pd.DataFrame = data["full_df"]  # type: ignore[assignment]

    pinn_model = train_pinn(x_train_scaled, x_train_raw, y_train_soh, y_train_rul, device, epochs=epochs)
    base_model = train_baseline_gru(x_train_scaled, y_train_soh, y_train_rul, device, epochs=epochs)

    pinn_soh_clean, pinn_std_clean, pinn_rul_clean = predict_pinn(pinn_model, x_test_scaled, device)
    base_soh_clean, base_rul_clean = predict_baseline(base_model, x_test_scaled, device)

    x_test_stressed_raw = apply_thermal_and_sensor_stress(x_test_raw, noise_ratio=0.10, temp_boost_c=15.0)
    n_test, seq_len, n_feat = x_test_stressed_raw.shape
    x_test_stressed_scaled = scaler.transform(x_test_stressed_raw.reshape(-1, n_feat)).reshape(n_test, seq_len, n_feat)

    pinn_soh_stress, pinn_std_stress, pinn_rul_stress = predict_pinn(pinn_model, x_test_stressed_scaled, device)
    base_soh_stress, base_rul_stress = predict_baseline(base_model, x_test_stressed_scaled, device)

    reports = [
        compute_regression_metrics("VoltGuard_PINN", "Clean_Unseen_B0018", y_test_soh, pinn_soh_clean, y_test_rul, pinn_rul_clean),
        compute_regression_metrics("Baseline_GRU", "Clean_Unseen_B0018", y_test_soh, base_soh_clean, y_test_rul, base_rul_clean),
        compute_regression_metrics("VoltGuard_PINN", "Thermal_Noise_Stress", y_test_soh, pinn_soh_stress, y_test_rul, pinn_rul_stress),
        compute_regression_metrics("Baseline_GRU", "Thermal_Noise_Stress", y_test_soh, base_soh_stress, y_test_rul, base_rul_stress),
    ]

    for rep in reports:
        logger.info(
            "[%s | %s] SoH MAE=%.4f, RMSE=%.4f, MAPE=%.2f%%, R2=%.4f | RUL MAE=%.2f cycles",
            rep.model_name,
            rep.regime,
            rep.soh_mae,
            rep.soh_rmse,
            rep.soh_mape_pct,
            rep.soh_r2,
            rep.rul_mae,
        )

    torch.save(
        {
            "state_dict": pinn_model.state_dict(),
            "num_features": len(FEATURE_COLUMNS),
            "seq_len": settings.sequence_length,
            "feature_columns": FEATURE_COLUMNS,
        },
        settings.models_dir / "voltguard_pinn.pt",
    )
    joblib.dump(scaler, settings.models_dir / "feature_scaler.joblib")
    full_df.to_csv(settings.reports_dir / "extracted_battery_features.csv", index=False)

    pred_df = pd.DataFrame(
        {
            "cycle": meta_test["cycle"].to_numpy(),
            "soh_true": y_test_soh,
            "pinn_soh_clean": pinn_soh_clean,
            "pinn_std_clean": pinn_std_clean,
            "base_soh_clean": base_soh_clean,
            "pinn_soh_stress": pinn_soh_stress,
            "base_soh_stress": base_soh_stress,
            "rul_true": y_test_rul,
            "pinn_rul_clean": pinn_rul_clean,
            "base_rul_clean": base_rul_clean,
        }
    )
    pred_df.to_csv(settings.reports_dir / "b0018_predictions.csv", index=False)

    metrics_payload = [rep.__dict__ for rep in reports]
    with open(settings.reports_dir / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return {"metrics": metrics_payload, "predictions": pred_df}


if __name__ == "__main__":
    run_training_and_benchmark()