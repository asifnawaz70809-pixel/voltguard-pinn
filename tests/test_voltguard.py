"""Automated unit & integration tests for VoltGuard PINN physics, ONNX, optimizer, and API."""

from __future__ import annotations

import numpy as np
import torch
from fastapi.testclient import TestClient

from src.api import app
from src.data_loader import NASABatteryDataLoader
from src.load_optimizer import OptimizerConfig, forecast_24h_solar_and_load, optimize_battery_schedule
from src.physics_features import FEATURE_COLUMNS, ElectrochemicalFeatureExtractor
from src.pinn_model import PhysicsInformedBatteryLoss, VoltGuardPINN


def test_physics_feature_extraction_shapes_and_bounds() -> None:
    loader = NASABatteryDataLoader()
    cycles = loader.load_battery("B0005")
    df = ElectrochemicalFeatureExtractor().extract_battery_features(cycles)

    assert len(df) == len(cycles)
    for col in FEATURE_COLUMNS:
        assert col in df.columns
        assert not df[col].isna().any()
    assert (df["soh"] > 0.5).all() and (df["soh"] <= 1.15).all()
    assert (df["internal_resistance_ohm"] > 0.0).all()


def test_pinn_forward_and_physics_loss() -> None:
    model = VoltGuardPINN(num_features=len(FEATURE_COLUMNS))
    criterion = PhysicsInformedBatteryLoss()

    x_scaled = torch.randn(8, 16, len(FEATURE_COLUMNS))
    x_raw = torch.abs(torch.randn(8, 16, len(FEATURE_COLUMNS)))
    soh_true = torch.full((8,), 0.85)
    rul_true = torch.full((8,), 60.0)

    soh_pred, soh_std, rul_pred = model(x_scaled)
    assert soh_pred.shape == (8, 1)
    assert soh_std.shape == (8, 1)
    assert rul_pred.shape == (8, 1)
    assert (soh_std > 0.0).all()

    loss, breakdown = criterion(soh_pred, soh_std, rul_pred, soh_true, rul_true, x_raw)
    assert torch.isfinite(loss)
    assert "arrhenius" in breakdown and "monotonic" in breakdown


def test_24h_load_optimizer_respects_soc_and_saves_cost() -> None:
    forecast_df = forecast_24h_solar_and_load(peak_solar_kw=7.0)
    cfg = OptimizerConfig(battery_capacity_kwh=13.5, soh=0.90, initial_soc=0.45, min_soc=0.15, max_soc=0.95)
    result = optimize_battery_schedule(forecast_df, cfg)

    sched = result["schedule"]
    summary = result["summary"]
    assert len(sched) == 24
    assert (sched["battery_soc_pct"] >= 14.9).all()
    assert (sched["battery_soc_pct"] <= 95.1).all()
    assert summary["daily_net_savings_usd"] > 0.0


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    opt_resp = client.post("/optimize-schedule", json={"peak_solar_kw": 6.5, "soh": 0.88})
    assert opt_resp.status_code == 200
    assert len(opt_resp.json()["hourly_schedule"]) == 24