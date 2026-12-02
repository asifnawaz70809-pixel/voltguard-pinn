"""Electrochemical & BMS domain feature extraction (dQ/dV ICA, CC/CV, IR proxy, Arrhenius)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.config import settings
from src.data_loader import CycleTelemetry

FEATURE_COLUMNS: List[str] = [
    "cycle_norm",
    "cc_cv_ratio",
    "charge_duration_s",
    "discharge_duration_s",
    "internal_resistance_ohm",
    "ica_peak_height",
    "ica_peak_voltage",
    "mean_discharge_voltage",
    "voltage_drop_rate",
    "max_discharge_temp_c",
    "temp_rise_delta_c",
    "arrhenius_cycle_stress",
    "cumulative_arrhenius_stress",
]


class ElectrochemicalFeatureExtractor:
    """Transforms raw cycle-level BMS waveforms into physics-informed tabular & sequence tensors."""

    def __init__(
        self,
        nominal_capacity_ah: float = settings.nominal_capacity_ah,
        eol_soh_threshold: float = settings.eol_soh_threshold,
    ) -> None:
        self.nominal_capacity_ah = nominal_capacity_ah
        self.eol_soh_threshold = eol_soh_threshold

    def extract_battery_features(self, cycles: List[CycleTelemetry]) -> pd.DataFrame:
        """Compute per-cycle electrochemical indicators, SoH, and RUL ground truth."""
        rows: List[Dict[str, float | int | str]] = []
        cumulative_arrhenius = 0.0

        for cyc in cycles:
            soh = float(cyc.capacity_ah / self.nominal_capacity_ah)

            # 1. CC/CV Duration Ratio during charging
            cc_cv_ratio, chg_dur = self._compute_cc_cv_ratio(
                cyc.charge_time_s, cyc.charge_voltage_v, cyc.charge_current_a
            )

            # 2. Internal Resistance Proxy (|ΔV / ΔI|) at discharge onset
            r_internal = self._compute_internal_resistance(
                cyc.charge_voltage_v, cyc.discharge_voltage_v, cyc.discharge_current_a
            )

            # 3. Incremental Capacity Analysis (dQ/dV) peak height & voltage position
            ica_height, ica_volt = self._compute_ica_features(
                cyc.discharge_time_s, cyc.discharge_voltage_v, cyc.discharge_current_a
            )

            # 4. Discharge voltage kinematics
            dis_dur = float(cyc.discharge_time_s[-1] - cyc.discharge_time_s[0])
            mean_v = float(np.mean(cyc.discharge_voltage_v))
            v_drop_rate = float(
                (cyc.discharge_voltage_v[0] - cyc.discharge_voltage_v[-1]) / max(dis_dur, 1.0)
            )

            # 5. Arrhenius Thermal Stress Integral across charge + discharge
            cycle_arrhenius = self._compute_arrhenius_integral(
                cyc.charge_time_s, cyc.charge_temp_c
            ) + self._compute_arrhenius_integral(
                cyc.discharge_time_s, cyc.discharge_temp_c
            )
            cumulative_arrhenius += cycle_arrhenius

            max_temp = float(np.max(cyc.discharge_temp_c))
            temp_rise = float(np.max(cyc.discharge_temp_c) - np.min(cyc.discharge_temp_c))

            rows.append(
                {
                    "battery_id": cyc.battery_id,
                    "cycle": int(cyc.cycle_index),
                    "cycle_norm": float(cyc.cycle_index) / 200.0,
                    "capacity_ah": float(cyc.capacity_ah),
                    "soh": soh,
                    "cc_cv_ratio": cc_cv_ratio,
                    "charge_duration_s": chg_dur,
                    "discharge_duration_s": dis_dur,
                    "internal_resistance_ohm": r_internal,
                    "ica_peak_height": ica_height,
                    "ica_peak_voltage": ica_volt,
                    "mean_discharge_voltage": mean_v,
                    "voltage_drop_rate": v_drop_rate,
                    "max_discharge_temp_c": max_temp,
                    "temp_rise_delta_c": temp_rise,
                    "arrhenius_cycle_stress": cycle_arrhenius,
                    "cumulative_arrhenius_stress": cumulative_arrhenius,
                }
            )

        df = pd.DataFrame(rows).sort_values("cycle").reset_index(drop=True)
        df["rul"] = self._compute_rul_targets(df["soh"].to_numpy())
        return df

    def _compute_cc_cv_ratio(
        self, time_s: np.ndarray, voltage_v: np.ndarray, current_a: np.ndarray
    ) -> Tuple[float, float]:
        """Separate Constant-Current (CC) phase from Constant-Voltage (CV) taper phase."""
        total_dur = float(max(time_s[-1] - time_s[0], 1.0))
        v_max = float(np.max(voltage_v))
        cv_mask = (voltage_v >= (v_max - 0.02)) & (current_a < 0.90 * np.max(current_a))
        if np.any(cv_mask):
            first_cv_idx = int(np.argmax(cv_mask))
            cc_dur = float(max(time_s[first_cv_idx] - time_s[0], 1.0))
            cv_dur = float(max(total_dur - cc_dur, 1.0))
        else:
            cc_dur = total_dur
            cv_dur = 1.0
        return float(np.clip(cc_dur / cv_dur, 0.05, 25.0)), total_dur

    def _compute_internal_resistance(
        self, chg_v: np.ndarray, dis_v: np.ndarray, dis_i: np.ndarray
    ) -> float:
        """Estimate DC internal resistance R_dc = |ΔV / ΔI| at discharge step onset."""
        v_rest = float(chg_v[-1]) if len(chg_v) > 0 else float(dis_v[0] + 0.08)
        v_load = float(dis_v[0])
        delta_v = abs(v_rest - v_load)
        delta_i = max(abs(float(dis_i[0])), 0.25)
        r_est = delta_v / delta_i
        return float(np.clip(r_est, 0.01, 0.50))

    def _compute_ica_features(
        self, time_s: np.ndarray, voltage_v: np.ndarray, current_a: np.ndarray
    ) -> Tuple[float, float]:
        """Compute Incremental Capacity (dQ/dV) curve and extract dominant phase peak."""
        if len(time_s) < 15:
            return 1.5, 3.75

        dt_hours = np.diff(time_s, prepend=time_s[0]) / 3600.0
        q_ah = np.cumsum(np.abs(current_a) * dt_hours)

        v_min = max(2.8, float(np.min(voltage_v)) + 0.05)
        v_max = min(4.15, float(np.max(voltage_v)) - 0.05)
        if v_max - v_min < 0.25:
            return 1.5, 3.75

        order = np.argsort(voltage_v)
        v_sorted = voltage_v[order]
        q_sorted = q_ah[order]

        v_grid = np.linspace(v_min, v_max, 64)
        q_interp = np.interp(v_grid, v_sorted, q_sorted)

        dq_dv = np.abs(np.gradient(q_interp, v_grid))
        win = min(11, len(dq_dv) if len(dq_dv) % 2 == 1 else len(dq_dv) - 1)
        if win >= 5:
            dq_dv = savgol_filter(dq_dv, window_length=win, polyorder=2)

        peak_idx = int(np.argmax(dq_dv))
        return float(np.clip(dq_dv[peak_idx], 0.1, 15.0)), float(v_grid[peak_idx])

    def _compute_arrhenius_integral(self, time_s: np.ndarray, temp_c: np.ndarray) -> float:
        """Integrate Arrhenius thermal acceleration factor over cycle duration (normalized hours)."""
        if len(time_s) < 2:
            return 0.0
        temp_k = np.clip(temp_c + 273.15, 250.0, 360.0)
        rate = np.exp(
            -(settings.activation_energy_ea / settings.gas_constant_r)
            * ((1.0 / temp_k) - (1.0 / settings.reference_temp_k))
        )
        dt_hours = np.diff(time_s, prepend=time_s[0]) / 3600.0
        return float(np.sum(rate * dt_hours))

    def _compute_rul_targets(self, soh_series: np.ndarray) -> np.ndarray:
        """Compute cycles remaining until End-of-Life (SoH <= threshold)."""
        n = len(soh_series)
        eol_indices = np.where(soh_series <= self.eol_soh_threshold)[0]
        if len(eol_indices) > 0:
            eol_idx = int(eol_indices[0])
        else:
            tail = max(5, n // 4)
            slope = (soh_series[-1] - soh_series[-tail]) / max(tail - 1, 1)
            slope = min(slope, -1e-4)
            rem = max(0.0, (soh_series[-1] - self.eol_soh_threshold) / abs(slope))
            eol_idx = int(n - 1 + rem)

        rul = np.array([max(0.0, float(eol_idx - i)) for i in range(n)], dtype=np.float32)
        return rul


def build_sequence_dataset(
    df: pd.DataFrame,
    feature_cols: List[str] = FEATURE_COLUMNS,
    seq_len: int = settings.sequence_length,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Create sliding-window sequence tensors (N, seq_len, F) per battery with zero cross-boundary bleed."""
    x_list, y_soh_list, y_rul_list, meta_rows = [], [], [], []

    for battery_id, group in df.groupby("battery_id", sort=False):
        group = group.sort_values("cycle").reset_index(drop=True)
        feats = group[feature_cols].to_numpy(dtype=np.float32)
        soh = group["soh"].to_numpy(dtype=np.float32)
        rul = group["rul"].to_numpy(dtype=np.float32)

        if len(group) < seq_len:
            continue

        for end_idx in range(seq_len - 1, len(group)):
            start_idx = end_idx - seq_len + 1
            x_list.append(feats[start_idx : end_idx + 1])
            y_soh_list.append(soh[end_idx])
            y_rul_list.append(rul[end_idx])
            meta_rows.append(group.iloc[end_idx])

    x_arr = np.asarray(x_list, dtype=np.float32)
    y_soh_arr = np.asarray(y_soh_list, dtype=np.float32)
    y_rul_arr = np.asarray(y_rul_list, dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows).reset_index(drop=True)
    return x_arr, y_soh_arr, y_rul_arr, meta_df