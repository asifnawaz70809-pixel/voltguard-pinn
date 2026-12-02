"""24-Hour Solar + Tariff Smart Battery Charge/Discharge Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src.config import logger


@dataclass
class OptimizerConfig:
    """Physical and economic parameters for a residential/commercial Solar + ESS system."""

    battery_capacity_kwh: float = 13.5
    soh: float = 0.88
    initial_soc: float = 0.45
    min_soc: float = 0.15
    max_soc: float = 0.95
    max_charge_kw: float = 5.0
    max_discharge_kw: float = 5.0
    roundtrip_eff: float = 0.92
    replacement_cost_usd: float = 4500.0
    rated_cycle_life: float = 3500.0
    ambient_temp_c: float = 32.0


def forecast_24h_solar_and_load(
    peak_solar_kw: float = 6.5,
    base_load_kw: float = 1.4,
    peak_evening_load_kw: float = 3.8,
    cloud_factor: float = 0.90,
) -> pd.DataFrame:
    """Generate 24-hour Solar PV, load demand, and Time-of-Use tariff profiles."""
    hours = np.arange(24)

    solar_kw = np.where(
        (hours >= 6) & (hours <= 18),
        peak_solar_kw * cloud_factor * np.sin(np.pi * (hours - 6) / 12.0) ** 1.35,
        0.0,
    )

    morning_peak = 1.2 * np.exp(-0.5 * ((hours - 8.5) / 1.8) ** 2)
    evening_peak = (peak_evening_load_kw - base_load_kw) * np.exp(-0.5 * ((hours - 20.0) / 2.2) ** 2)
    load_kw = base_load_kw + morning_peak + evening_peak

    tariff_import = np.where(
        (hours >= 17) & (hours <= 22),
        0.36,
        np.where((hours >= 7) & (hours <= 16), 0.18, 0.10),
    )
    tariff_export = tariff_import * 0.45

    return pd.DataFrame(
        {
            "hour": hours,
            "solar_kw": np.round(solar_kw, 3),
            "load_kw": np.round(load_kw, 3),
            "tariff_import_usd": tariff_import,
            "tariff_export_usd": np.round(tariff_export, 3),
        }
    )


def optimize_battery_schedule(
    forecast_df: pd.DataFrame,
    cfg: OptimizerConfig | None = None,
) -> Dict[str, object]:
    """Solve 24-hour Linear Program minimizing grid import cost + thermal battery wear cost."""
    config = cfg or OptimizerConfig()
    T = len(forecast_df)
    usable_cap_kwh = max(1.0, config.battery_capacity_kwh * config.soh)
    eta_c = np.sqrt(config.roundtrip_eff)
    eta_d = np.sqrt(config.roundtrip_eff)

    thermal_mult = float(np.exp(0.035 * max(0.0, config.ambient_temp_c - 25.0)))
    deg_cost_per_kwh = (
        (config.replacement_cost_usd / (config.rated_cycle_life * usable_cap_kwh))
        * thermal_mult
        * (1.0 + max(0.0, 1.0 - config.soh))
    )

    solar = forecast_df["solar_kw"].to_numpy(dtype=float)
    load = forecast_df["load_kw"].to_numpy(dtype=float)
    c_imp = forecast_df["tariff_import_usd"].to_numpy(dtype=float)
    c_exp = forecast_df["tariff_export_usd"].to_numpy(dtype=float)

    n_vars = 4 * T
    c_obj = np.zeros(n_vars)
    c_obj[0:T] = c_imp
    c_obj[T : 2 * T] = -c_exp
    c_obj[2 * T : 3 * T] = deg_cost_per_kwh
    c_obj[3 * T : 4 * T] = deg_cost_per_kwh

    A_eq = np.zeros((T, n_vars))
    b_eq = load - solar
    for t in range(T):
        A_eq[t, t] = 1.0
        A_eq[t, T + t] = -1.0
        A_eq[t, 2 * T + t] = -1.0
        A_eq[t, 3 * T + t] = 1.0

    e_init = config.initial_soc * usable_cap_kwh
    e_min = config.min_soc * usable_cap_kwh
    e_max = config.max_soc * usable_cap_kwh

    A_ub_list: List[np.ndarray] = []
    b_ub_list: List[float] = []

    for t in range(T):
        row_max = np.zeros(n_vars)
        row_max[2 * T : 2 * T + t + 1] = eta_c
        row_max[3 * T : 3 * T + t + 1] = -1.0 / eta_d
        A_ub_list.append(row_max)
        b_ub_list.append(e_max - e_init)

        row_min = -row_max.copy()
        A_ub_list.append(row_min)
        b_ub_list.append(e_init - e_min)

    row_end = np.zeros(n_vars)
    row_end[2 * T : 3 * T] = -eta_c
    row_end[3 * T : 4 * T] = 1.0 / eta_d
    A_ub_list.append(row_end)
    b_ub_list.append(e_init - max(e_min, (config.initial_soc - 0.05) * usable_cap_kwh))

    bounds = (
        [(0.0, 25.0)] * T
        + [(0.0, 25.0)] * T
        + [(0.0, config.max_charge_kw)] * T
        + [(0.0, config.max_discharge_kw)] * T
    )

    res = linprog(
        c=c_obj,
        A_ub=np.asarray(A_ub_list),
        b_ub=np.asarray(b_ub_list),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not res.success:
        logger.error("LP optimization failed: %s", res.message)
        raise RuntimeError(f"Battery schedule optimization failed: {res.message}")

    p_in = res.x[0:T]
    p_out = res.x[T : 2 * T]
    p_chg = res.x[2 * T : 3 * T]
    p_dis = res.x[3 * T : 4 * T]

    soc_trajectory = np.empty(T)
    e_curr = e_init
    for t in range(T):
        e_curr = e_curr + eta_c * p_chg[t] - (1.0 / eta_d) * p_dis[t]
        soc_trajectory[t] = np.clip(e_curr / usable_cap_kwh, 0.0, 1.0)

    net_no_bat = load - solar
    baseline_cost_usd = float(
        np.sum(np.maximum(net_no_bat, 0.0) * c_imp - np.maximum(-net_no_bat, 0.0) * c_exp)
    )
    optimized_grid_cost_usd = float(np.sum(p_in * c_imp - p_out * c_exp))
    degradation_cost_usd = float(np.sum((p_chg + p_dis) * deg_cost_per_kwh))
    total_optimized_cost_usd = optimized_grid_cost_usd + degradation_cost_usd
    net_savings_usd = baseline_cost_usd - total_optimized_cost_usd

    schedule_df = forecast_df.copy()
    schedule_df["grid_import_kw"] = np.round(p_in, 3)
    schedule_df["grid_export_kw"] = np.round(p_out, 3)
    schedule_df["battery_charge_kw"] = np.round(p_chg, 3)
    schedule_df["battery_discharge_kw"] = np.round(p_dis, 3)
    schedule_df["battery_soc_pct"] = np.round(soc_trajectory * 100.0, 1)

    return {
        "schedule": schedule_df,
        "summary": {
            "usable_capacity_kwh": round(usable_cap_kwh, 2),
            "degradation_cost_per_kwh": round(deg_cost_per_kwh, 4),
            "baseline_no_battery_cost_usd": round(baseline_cost_usd, 2),
            "optimized_grid_cost_usd": round(optimized_grid_cost_usd, 2),
            "battery_wear_cost_usd": round(degradation_cost_usd, 2),
            "total_optimized_cost_usd": round(total_optimized_cost_usd, 2),
            "daily_net_savings_usd": round(net_savings_usd, 2),
            "annualized_savings_usd": round(net_savings_usd * 365.0, 2),
        },
    }