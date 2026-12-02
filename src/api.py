"""FastAPI production backend serving ONNX PINN battery health inference & 24h smart scheduling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import logger, settings
from src.data_loader import NASABatteryDataLoader
from src.load_optimizer import (
    OptimizerConfig,
    forecast_24h_solar_and_load,
    optimize_battery_schedule,
)
from src.physics_features import FEATURE_COLUMNS, ElectrochemicalFeatureExtractor

app = FastAPI(
    title="VoltGuard PINN API",
    description="Physics-Informed Battery Health (SoH/RUL) & Smart Solar-Tariff Charge Optimizer",
    version="1.0.0",
)


class BatteryPredictRequest(BaseModel):
    """Input sequence of cycle-level physics features: shape (seq_len, 13)."""

    battery_id: str = Field(default="B0018")
    sequence_features: List[List[float]] = Field(
        ...,
        description="2D array [seq_len x 13] matching FEATURE_COLUMNS order.",
    )


class BatteryPredictResponse(BaseModel):
    battery_id: str
    soh_percent: float
    soh_uncertainty_pct: float
    rul_cycles: float
    early_failure_alert: bool
    alert_reason: str


class ScheduleOptimizeRequest(BaseModel):
    battery_capacity_kwh: float = Field(default=13.5, gt=1.0, le=500.0)
    soh: float = Field(default=0.88, ge=0.40, le=1.05)
    initial_soc: float = Field(default=0.45, ge=0.10, le=0.95)
    peak_solar_kw: float = Field(default=6.5, ge=0.0, le=100.0)
    base_load_kw: float = Field(default=1.4, ge=0.1, le=50.0)
    peak_evening_load_kw: float = Field(default=3.8, ge=0.2, le=80.0)
    cloud_factor: float = Field(default=0.90, ge=0.1, le=1.0)
    ambient_temp_c: float = Field(default=32.0, ge=-10.0, le=60.0)


class RuntimeEngine:
    """Lazy-loaded singleton holding ONNXRuntime session and feature scaler."""

    def __init__(self) -> None:
        self.session: Optional[ort.InferenceSession] = None
        self.scaler = None

    def ensure_loaded(self) -> None:
        onnx_path = settings.models_dir / "voltguard_pinn.onnx"
        scaler_path = settings.models_dir / "feature_scaler.joblib"
        if not onnx_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                "Model artifacts missing. Run `python -m src.train_eval` and `python -m src.export_onnx` first."
            )
        if self.session is None:
            self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        if self.scaler is None:
            self.scaler = joblib.load(scaler_path)

    def predict(self, seq_array: np.ndarray) -> tuple[float, float, float]:
        self.ensure_loaded()
        assert self.session is not None and self.scaler is not None

        if seq_array.ndim != 2 or seq_array.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError(
                f"Expected shape (seq_len, {len(FEATURE_COLUMNS)}), got {seq_array.shape}"
            )

        # Pad or trim to configured sequence length
        target_len = settings.sequence_length
        if seq_array.shape[0] < target_len:
            pad_rows = np.repeat(seq_array[0:1], target_len - seq_array.shape[0], axis=0)
            seq_array = np.vstack([pad_rows, seq_array])
        elif seq_array.shape[0] > target_len:
            seq_array = seq_array[-target_len:]

        scaled = self.scaler.transform(seq_array).astype(np.float32)[None, :, :]
        soh, std, rul = self.session.run(None, {"telemetry_sequence": scaled})
        return float(soh[0, 0]), float(std[0, 0]), float(rul[0, 0])


engine = RuntimeEngine()


@app.get("/health")
def health_check() -> Dict[str, object]:
    """Liveness and ONNX model readiness probe."""
    onnx_ready = (settings.models_dir / "voltguard_pinn.onnx").exists()
    return {
        "status": "healthy",
        "service": "VoltGuard PINN",
        "onnx_model_ready": onnx_ready,
        "feature_count": len(FEATURE_COLUMNS),
    }


@app.post("/predict-battery", response_model=BatteryPredictResponse)
def predict_battery(req: BatteryPredictRequest) -> BatteryPredictResponse:
    """Run real-time ONNX PINN inference for SoH %, uncertainty bounds, and RUL cycles."""
    try:
        arr = np.asarray(req.sequence_features, dtype=np.float32)
        soh, std, rul = engine.predict(arr)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    soh_pct = round(soh * 100.0, 2)
    std_pct = round(std * 100.0, 2)
    rul_clean = round(max(0.0, rul), 1)

    # Early-failure risk classification
    latest_temp = float(arr[-1, 9]) if arr.shape[1] > 9 else 25.0
    latest_ir = float(arr[-1, 4]) if arr.shape[1] > 4 else 0.05

    alert = False
    reasons: List[str] = []
    if soh <= settings.eol_soh_threshold + 0.05:
        alert = True
        reasons.append(f"SoH ({soh_pct}%) approaching 70% End-of-Life threshold")
    if rul_clean <= 25.0:
        alert = True
        reasons.append(f"Low Remaining Useful Life ({rul_clean} cycles)")
    if latest_temp >= 42.0:
        alert = True
        reasons.append(f"Elevated cell temperature ({latest_temp:.1f}°C)")
    if latest_ir >= 0.09:
        alert = True
        reasons.append(f"High internal impedance ({latest_ir:.3f} Ω)")

    return BatteryPredictResponse(
        battery_id=req.battery_id,
        soh_percent=soh_pct,
        soh_uncertainty_pct=std_pct,
        rul_cycles=rul_clean,
        early_failure_alert=alert,
        alert_reason="; ".join(reasons) if reasons else "Nominal electrochemical health",
    )


@app.post("/optimize-schedule")
def optimize_schedule(req: ScheduleOptimizeRequest) -> Dict[str, object]:
    """Compute 24-hour optimal battery charge/discharge schedule minimizing tariff + wear cost."""
    forecast_df = forecast_24h_solar_and_load(
        peak_solar_kw=req.peak_solar_kw,
        base_load_kw=req.base_load_kw,
        peak_evening_load_kw=req.peak_evening_load_kw,
        cloud_factor=req.cloud_factor,
    )
    cfg = OptimizerConfig(
        battery_capacity_kwh=req.battery_capacity_kwh,
        soh=req.soh,
        initial_soc=req.initial_soc,
        ambient_temp_c=req.ambient_temp_c,
    )
    result = optimize_battery_schedule(forecast_df, cfg)
    schedule_df: pd.DataFrame = result["schedule"]  # type: ignore[assignment]
    return {
        "summary": result["summary"],
        "hourly_schedule": schedule_df.to_dict(orient="records"),
    }


@app.get("/simulate-stream")
def simulate_stream(battery_id: str = "B0018", cycle_index: int = 80) -> Dict[str, object]:
    """Stream a real or simulated BMS telemetry window through ONNX PINN for live demos."""
    loader = NASABatteryDataLoader()
    extractor = ElectrochemicalFeatureExtractor()
    cycles = loader.load_battery(battery_id)
    df = extractor.extract_battery_features(cycles)

    end_idx = min(max(settings.sequence_length, cycle_index), len(df))
    window_df = df.iloc[end_idx - settings.sequence_length : end_idx]
    seq_features = window_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    pred = predict_battery(
        BatteryPredictRequest(
            battery_id=battery_id,
            sequence_features=seq_features.tolist(),
        )
    )
    return {
        "battery_id": battery_id,
        "current_cycle": int(window_df.iloc[-1]["cycle"]),
        "ground_truth_soh_pct": round(float(window_df.iloc[-1]["soh"]) * 100.0, 2),
        "ground_truth_rul_cycles": round(float(window_df.iloc[-1]["rul"]), 1),
        "latest_telemetry": window_df.iloc[-1][FEATURE_COLUMNS].to_dict(),
        "prediction": pred.model_dump(),
    }