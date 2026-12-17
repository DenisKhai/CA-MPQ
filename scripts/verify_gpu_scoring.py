#!/usr/bin/env python3
"""Numerically verify pair scoring on CPU and CUDA 0/1 using synthetic logits.

This verifies the implementation only. It does not evaluate any language model,
and timings cover only the scoring kernels.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive_quant.scoring import score_pair, score_pair_grid, score_direct_grid


def reference_grid(base, down, up, targets):
    keys = ("additive", "proposed", "direct_vector", "mean_log_compensation")
    result = {key: np.zeros((len(down), len(up))) for key in keys}
    identity_error = 0.0
    for i, left in enumerate(down):
        for j, right in enumerate(up):
            scalar = score_pair(base, left, right, targets).to_dict()
            identity_error = max(identity_error, abs(scalar["proposed"] - scalar["predicted_nll"]))
            for key in keys:
                result[key][i, j] = scalar[key]
    return result, identity_error


def synchronize(device):
    if device.startswith("cuda:"):
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda:0", "cuda:1"])
    parser.add_argument("--output", type=Path, default=Path("results/verification/gpu_scoring.json"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(4)
    rng = np.random.default_rng(20261215)
    shape = (32, 32000)
    base = rng.normal(0, 3, shape).astype(np.float32)
    down = [(base + rng.normal(0, 0.3, shape)).astype(np.float32) for _ in range(4)]
    up = [(base + rng.normal(0, 0.1, shape)).astype(np.float32) for _ in range(5)]
    targets = rng.integers(0, shape[1], shape[0])
    reference_started = time.perf_counter()
    expected, identity_error = reference_grid(base, down, up, targets)
    reference_seconds = time.perf_counter() - reference_started
    extreme = (
        np.zeros((2, 2)),
        [np.array([[2000.0, -2000.0], [372.0, -372.0]])],
        [np.array([[-2000.0, 2000.0], [-372.0, 372.0]])],
        np.array([0, 0]),
    )
    extreme_expected, _ = reference_grid(*extreme)
    audit_result = {
        "scope": "Synthetic numerical verification only; no language model evaluation",
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "numpy": np.__version__,
        "cpu_threads": torch.get_num_threads(),
        "seed": 20261215,
        "tokens": shape[0],
        "vocabulary": shape[1],
        "down_variants": len(down),
        "up_variants": len(up),
        "input_dtype": "float32",
        "computation_dtype": "float64",
        "token_chunk": 8,
        "reference": "Independent scalar score_pair logsumexp and cross_entropy",
        "reference_seconds": reference_seconds,
        "reference_max_identity_error": identity_error,
        "fallback_cases": ["zero underflowed inner product", "positive subnormal inner product"],
        "timing_scope": "Wall time includes CPU input packing, CPU/GPU transfer, scoring, output transfer; one warmup excluded",
        "tolerance": {"absolute": 1e-9, "relative": 1e-12},
        "devices": [],
    }
    for device in args.devices:
        item = {"device": device, "passed": False}
        try:
            if device.startswith("cuda:"):
                item["name"] = torch.cuda.get_device_name(device)
                torch.cuda.reset_peak_memory_stats(device)
                before_allocated = torch.cuda.memory_allocated(device)
            else:
                before_allocated = 0
            score_pair_grid(base, down, up, targets, device=device)
            synchronize(device)
            times = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                actual = score_pair_grid(base, down, up, targets, device=device)
                synchronize(device)
                times.append(time.perf_counter() - started)
            item["max_absolute_error"] = {
                key: float(np.max(np.abs(actual[key] - values))) for key, values in expected.items()
            }
            for key in expected:
                np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-9)
            actual_extreme = score_pair_grid(*extreme, device=device)
            item["extreme_fallback_max_absolute_error"] = {
                key: float(np.max(np.abs(actual_extreme[key] - values)))
                for key, values in extreme_expected.items()
            }
            for key in extreme_expected:
                np.testing.assert_allclose(actual_extreme[key], extreme_expected[key], rtol=1e-12, atol=1e-9)
            modes = {
                "proposed_without_direct": lambda: score_pair_grid(
                    base, down, up, targets, device=device, include_direct=False
                ),
                "direct_only": lambda: score_direct_grid(base, down, up, device=device),
            }
            item["selected_criterion_modes"] = {}
            for name, operation in modes.items():
                operation()
                synchronize(device)
                mode_times = []
                for _ in range(args.repeats):
                    mode_started = time.perf_counter()
                    mode_values = operation()
                    synchronize(device)
                    mode_times.append(time.perf_counter() - mode_started)
                for key, values in mode_values.items():
                    np.testing.assert_allclose(values, expected[key], rtol=1e-12, atol=1e-9)
                item["selected_criterion_modes"][name] = {
                    "max_absolute_error": {
                        key: float(np.max(np.abs(values - expected[key])))
                        for key, values in mode_values.items()
                    },
                    "seconds": mode_times,
                    "median_seconds": statistics.median(mode_times),
                }
            item.update(passed=True, seconds=times, median_seconds=statistics.median(times))
            if device.startswith("cuda:"):
                item["peak_additional_allocated_bytes"] = (
                    torch.cuda.max_memory_allocated(device) - before_allocated
                )
                torch.cuda.empty_cache()
        except Exception as error:
            item["error"] = f"{type(error).__name__}: {error}"
        audit_result["devices"].append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    audit_result["passed"] = all(item["passed"] for item in audit_result["devices"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit_result, indent=2, allow_nan=False) + "\n")
    return 0 if audit_result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
