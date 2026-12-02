"""Export trained VoltGuardPINN to ONNX and verify numerical parity & CPU edge latency."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.config import logger, settings
from src.pinn_model import VoltGuardPINN


def export_pinn_to_onnx(
    checkpoint_path: Path | None = None,
    onnx_output_path: Path | None = None,
) -> Dict[str, float | str]:
    """Convert PyTorch checkpoint to dynamic-batch ONNX graph and validate with ONNXRuntime."""
    ckpt_path = checkpoint_path or (settings.models_dir / "voltguard_pinn.pt")
    out_path = onnx_output_path or (settings.models_dir / "voltguard_pinn.onnx")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run src.train_eval first.")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    num_features = int(checkpoint["num_features"])
    seq_len = int(checkpoint["seq_len"])

    model = VoltGuardPINN(num_features=num_features)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    dummy_input = torch.randn(1, seq_len, num_features, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["telemetry_sequence"],
        output_names=["soh_pred", "soh_std", "rul_pred"],
        dynamic_axes={
            "telemetry_sequence": {0: "batch_size"},
            "soh_pred": {0: "batch_size"},
            "soh_std": {0: "batch_size"},
            "rul_pred": {0: "batch_size"},
        },
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_soh, pt_std, pt_rul = model(dummy_input)

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_soh, ort_std, ort_rul = session.run(
        None, {"telemetry_sequence": dummy_input.numpy()}
    )

    max_diff_soh = float(np.max(np.abs(pt_soh.numpy() - ort_soh)))
    max_diff_rul = float(np.max(np.abs(pt_rul.numpy() - ort_rul)))

    if max_diff_soh > 1e-4 or max_diff_rul > 1e-3:
        raise RuntimeError(
            f"ONNX numerical parity check failed: diff_soh={max_diff_soh}, diff_rul={max_diff_rul}"
        )

    sample_np = dummy_input.numpy()
    start_t = time.perf_counter()
    for _ in range(100):
        session.run(None, {"telemetry_sequence": sample_np})
    avg_latency_ms = ((time.perf_counter() - start_t) / 100.0) * 1000.0

    summary = {
        "onnx_path": str(out_path),
        "max_diff_soh": max_diff_soh,
        "max_diff_rul": max_diff_rul,
        "cpu_latency_ms": round(avg_latency_ms, 3),
    }
    logger.info(
        "ONNX export verified at %s | SoH diff=%.2e | Edge CPU latency=%.3f ms",
        out_path,
        max_diff_soh,
        avg_latency_ms,
    )
    return summary


if __name__ == "__main__":
    export_pinn_to_onnx()