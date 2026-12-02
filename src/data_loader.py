"""NASA PCoE Li-Ion Battery Aging Dataset loader with physics-based BMS simulator fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.io import loadmat

from src.config import logger, settings


@dataclass
class CycleTelemetry:
    """Raw time-series measurements for a single charge + discharge cycle."""

    battery_id: str
    cycle_index: int
    capacity_ah: float
    ambient_temp_c: float
    # Charge phase waveforms
    charge_time_s: np.ndarray
    charge_voltage_v: np.ndarray
    charge_current_a: np.ndarray
    charge_temp_c: np.ndarray
    # Discharge phase waveforms
    discharge_time_s: np.ndarray
    discharge_voltage_v: np.ndarray
    discharge_current_a: np.ndarray
    discharge_temp_c: np.ndarray


class NASABatteryDataLoader:
    """Loads NASA PCoE .mat battery aging files or synthesizes physically faithful telemetry."""

    BATTERY_PROFILES: Dict[str, Dict[str, float]] = {
        "B0005": {"cycles": 168, "init_cap": 1.86, "ambient_c": 24.0, "deg_rate": 0.0021, "r0": 0.048, "seed": 101},
        "B0006": {"cycles": 168, "init_cap": 2.04, "ambient_c": 24.0, "deg_rate": 0.0029, "r0": 0.045, "seed": 202},
        "B0007": {"cycles": 168, "init_cap": 1.89, "ambient_c": 24.0, "deg_rate": 0.0018, "r0": 0.047, "seed": 303},
        "B0018": {"cycles": 132, "init_cap": 1.86, "ambient_c": 26.0, "deg_rate": 0.0026, "r0": 0.050, "seed": 404},
    }

    def __init__(self, data_dir: Optional[Path] = None, nominal_capacity_ah: float = 2.0) -> None:
        self.data_dir = Path(data_dir) if data_dir else settings.data_dir
        self.nominal_capacity_ah = nominal_capacity_ah

    def load_battery(self, battery_id: str) -> List[CycleTelemetry]:
        """Load a battery's full cycle history from .mat if present, else synthesize physically."""
        mat_path = self.data_dir / f"{battery_id}.mat"
        if mat_path.exists():
            logger.info("Loading real NASA PCoE dataset from %s", mat_path)
            return self._parse_nasa_mat(mat_path, battery_id)

        logger.warning(
            "File %s not found. Generating physics-coupled electrochemical BMS telemetry for %s.",
            mat_path,
            battery_id,
        )
        return self._simulate_electrochemical_battery(battery_id)

    def load_all_batteries(
        self, battery_ids: Optional[List[str]] = None
    ) -> Dict[str, List[CycleTelemetry]]:
        """Load all requested batteries into a dictionary keyed by battery ID."""
        ids = battery_ids or list(self.BATTERY_PROFILES.keys())
        return {bid: self.load_battery(bid) for bid in ids}

    def _parse_nasa_mat(self, mat_path: Path, battery_id: str) -> List[CycleTelemetry]:
        """Parse NASA Ames Prognostics Center of Excellence .mat structure."""
        raw = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        battery_struct = raw[battery_id]
        cycles_raw = battery_struct.cycle

        telemetry_list: List[CycleTelemetry] = []
        last_charge = None
        discharge_idx = 0

        for entry in cycles_raw:
            ctype = str(entry.type).strip().lower()
            data = entry.data
            ambient = float(getattr(entry, "ambient_temperature", 24.0))

            if ctype == "charge":
                last_charge = {
                    "time": np.asarray(data.Time, dtype=np.float64),
                    "voltage": np.asarray(data.Voltage_measured, dtype=np.float64),
                    "current": np.asarray(data.Current_measured, dtype=np.float64),
                    "temp": np.asarray(data.Temperature_measured, dtype=np.float64),
                }
            elif ctype == "discharge" and last_charge is not None:
                cap = float(getattr(data, "Capacity", np.nan))
                if np.isnan(cap) or cap <= 0.2:
                    continue
                discharge_idx += 1
                telemetry_list.append(
                    CycleTelemetry(
                        battery_id=battery_id,
                        cycle_index=discharge_idx,
                        capacity_ah=cap,
                        ambient_temp_c=ambient,
                        charge_time_s=last_charge["time"],
                        charge_voltage_v=last_charge["voltage"],
                        charge_current_a=last_charge["current"],
                        charge_temp_c=last_charge["temp"],
                        discharge_time_s=np.asarray(data.Time, dtype=np.float64),
                        discharge_voltage_v=np.asarray(data.Voltage_measured, dtype=np.float64),
                        discharge_current_a=np.asarray(data.Current_measured, dtype=np.float64),
                        discharge_temp_c=np.asarray(data.Temperature_measured, dtype=np.float64),
                    )
                )

        if not telemetry_list:
            raise ValueError(f"No valid paired charge/discharge cycles parsed in {mat_path}")
        return telemetry_list

    def _simulate_electrochemical_battery(self, battery_id: str) -> List[CycleTelemetry]:
        """Generate realistic CC-CV charge & constant-current discharge waveforms with aging."""
        profile = self.BATTERY_PROFILES.get(
            battery_id,
            {"cycles": 150, "init_cap": 1.92, "ambient_c": 25.0, "deg_rate": 0.0023, "r0": 0.048, "seed": 999},
        )
        rng = np.random.default_rng(int(profile["seed"]))
        n_cycles = int(profile["cycles"])
        init_cap = float(profile["init_cap"])
        base_ambient = float(profile["ambient_c"])
        deg_rate = float(profile["deg_rate"])
        r0 = float(profile["r0"])

        cycles: List[CycleTelemetry] = []
        cumulative_stress = 0.0

        for k in range(1, n_cycles + 1):
            # Realistic thermal fluctuations + slight capacity regeneration spikes (NASA phenomenon)
            ambient_c = base_ambient + 2.5 * np.sin(2.0 * np.pi * k / 35.0) + rng.normal(0.0, 0.4)
            temp_k = ambient_c + 273.15
            arrhenius_factor = np.exp(
                -(settings.activation_energy_ea / settings.gas_constant_r)
                * ((1.0 / temp_k) - (1.0 / settings.reference_temp_k))
            )
            cumulative_stress += arrhenius_factor

            # SEI growth (sqrt) + active material loss (linear/accelerated knee) + rest regeneration
            sei_loss = deg_rate * 2.2 * np.sqrt(cumulative_stress)
            knee_loss = 0.000018 * (cumulative_stress ** 1.65)
            regen = 0.018 if (k % 28 == 0) else 0.0
            capacity_ah = max(
                1.10,
                init_cap * (1.0 - sei_loss - knee_loss) + regen + rng.normal(0.0, 0.004),
            )
            soh = capacity_ah / self.nominal_capacity_ah

            # Internal resistance grows inversely with SoH
            r_internal = r0 * (1.0 + 1.85 * max(0.0, 1.0 - soh))

            # --- 1. CC-CV Charge Curve (1.5A CC up to 4.2V, then CV taper down to 0.02A) ---
            cc_fraction = np.clip(0.72 - 0.45 * (1.0 - soh) + rng.normal(0.0, 0.008), 0.25, 0.80)
            total_charge_time = 5400.0 * (0.75 + 0.25 * soh)
            n_pts = 180
            t_chg = np.linspace(0.0, total_charge_time, n_pts)
            cc_cutoff_t = cc_fraction * total_charge_time

            v_chg = np.empty(n_pts)
            i_chg = np.empty(n_pts)
            temp_chg = np.empty(n_pts)

            for idx, t in enumerate(t_chg):
                if t <= cc_cutoff_t:
                    prog = t / max(cc_cutoff_t, 1.0)
                    i_val = 1.5 + rng.normal(0.0, 0.005)
                    v_ocv = 3.45 + 0.55 * (prog ** 0.75) + 0.12 * np.tanh(4.0 * (prog - 0.5))
                    v_val = min(4.20, v_ocv + i_val * r_internal + rng.normal(0.0, 0.003))
                    t_cell = ambient_c + 2.8 * prog + (i_val ** 2) * r_internal * 14.0
                else:
                    cv_prog = (t - cc_cutoff_t) / max(total_charge_time - cc_cutoff_t, 1.0)
                    v_val = 4.20 + rng.normal(0.0, 0.002)
                    i_val = max(0.02, 1.5 * np.exp(-3.8 * cv_prog) + rng.normal(0.0, 0.004))
                    t_cell = ambient_c + 2.8 * (1.0 - 0.45 * cv_prog)

                v_chg[idx] = v_val
                i_chg[idx] = i_val
                temp_chg[idx] = t_cell + rng.normal(0.0, 0.15)

            # --- 2. Constant-Current 2.0A Discharge Curve down to 2.7V ---
            i_dis_mag = 2.0
            total_dis_time = (capacity_ah / i_dis_mag) * 3600.0
            t_dis = np.linspace(0.0, total_dis_time, n_pts)
            dod = t_dis / max(total_dis_time, 1.0)

            v_ocv_dis = (
                4.18
                - 0.38 * dod
                - 0.14 * np.tanh(6.5 * (dod - 0.42))
                - 0.58 * (dod ** 4.2)
            )
            i_dis = -i_dis_mag + rng.normal(0.0, 0.006, size=n_pts)
            v_dis = v_ocv_dis - np.abs(i_dis) * r_internal * (1.0 + 0.35 * (dod ** 3))
            v_dis = np.clip(v_dis + rng.normal(0.0, 0.003, size=n_pts), 2.50, 4.22)

            temp_dis = (
                ambient_c
                + 9.5 * (dod ** 1.15) * (1.0 + 0.8 * (1.0 - soh))
                + rng.normal(0.0, 0.18, size=n_pts)
            )

            cycles.append(
                CycleTelemetry(
                    battery_id=battery_id,
                    cycle_index=k,
                    capacity_ah=float(capacity_ah),
                    ambient_temp_c=float(ambient_c),
                    charge_time_s=t_chg,
                    charge_voltage_v=v_chg,
                    charge_current_a=i_chg,
                    charge_temp_c=temp_chg,
                    discharge_time_s=t_dis,
                    discharge_voltage_v=v_dis,
                    discharge_current_a=i_dis,
                    discharge_temp_c=temp_dis,
                )
            )

        return cycles