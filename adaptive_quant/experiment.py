"""Run uniform baselines, sensitivity measurements and mixed-precision searches."""

from __future__ import annotations

import copy
import csv
import importlib.metadata
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import prepare_data
from .evaluation import Evaluator, resident_parameter_bytes
from .models import load_model
from .quantization import QuantizedModel
from .artifacts import write_json
from .search import exhaustive_pairs, measure_sensitivity, optimize


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(
        dict.fromkeys(k for row in rows for k in row if k not in ("config", "history", "test", "update"))
    )
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _search_matrices(quantizer, search_config):
    names = search_config.get("matrix_names", list(quantizer.names))
    unknown = set(names) - set(quantizer.names)
    if unknown:
        raise ValueError(f"Unknown search matrices: {sorted(unknown)}")
    if "max_matrices" in search_config and "matrix_names" not in search_config:
        count = min(int(search_config["max_matrices"]), len(names))
        indices = np.linspace(0, len(names) - 1, count, dtype=int)
        names = [names[i] for i in indices]
    if not names:
        raise ValueError("No matrices selected")
    return names


def _evaluate_baselines(model, quantizer, evaluator, data, baseline_label, out):
    # Include the calibration warmup in the evaluation counters.
    evaluator.evaluate(data["calibration"][:1])
    baselines = []
    for bits, label in ((16, baseline_label), (5, "W5"), (4, "W4"), (3, "W3")):
        print(f"Baseline {label}", flush=True)
        quantizer.set_config(dict.fromkeys(quantizer.names, bits))
        val = evaluator.evaluate(data["validation"])
        test = evaluator.evaluate(data["test"])
        baselines.append(
            {
                "method": label,
                "bits": bits,
                "size_bytes": quantizer.model_bytes(),
                "resident_parameter_bytes": resident_parameter_bytes(model),
                "validation_loss": val.loss,
                **test.to_dict(),
            }
        )
        write_json(out / "baselines.json", baselines)
    return baselines


def _evaluate_pairs(
    config, data, tokenizer, quantizer, evaluator, sensitivity, names, w4_size, logits_root, out
):
    """Reuse the initial calibration run, then advance only the calibration split."""
    seed = int(config.get("seed", 42))
    pair_cfg = config.get("pair_validation", {})
    subset = names[: int(pair_cfg.get("max_matrices", 6))]
    trial_count = int(pair_cfg.get("trials", 1))
    trials = []
    for trial in range(trial_count):
        print(f"Exhaustive pair validation trial {trial + 1}/{trial_count}", flush=True)
        if trial == 0:
            trial_data, trial_sensitivity = data["calibration"], sensitivity
        else:
            # Different source blocks, with official train/val/test separation.
            trial_config = copy.deepcopy(config)
            trial_config["seed"] = seed + trial
            dataset = trial_config.setdefault("dataset", {})
            cal_samples = len(data["calibration"])
            previous_skip = dataset.get("skip_blocks", 0)
            if isinstance(previous_skip, int):
                previous_skip = dict.fromkeys(("calibration", "validation", "test"), previous_skip)
            dataset["skip_blocks"] = {
                **previous_skip,
                "calibration": int(previous_skip.get("calibration", 0)) + trial * cal_samples,
            }
            dataset["seed"] = seed + trial
            extra = prepare_data(trial_config, tokenizer, out / "data" / f"trial_{trial:03d}")
            trial_data = extra["calibration"]
            trial_sensitivity = measure_sensitivity(
                quantizer,
                evaluator,
                trial_data,
                logits_root / f"trial_{trial:03d}",
                subset,
                config.get("max_cache_gb", 24),
            )
        pair_result = exhaustive_pairs(trial_sensitivity, quantizer, evaluator, trial_data, w4_size, subset)
        pair_result["trial"] = trial
        pair_result["seed"] = seed + trial
        trials.append(pair_result)
        write_json(out / "pair_trials.json", trials)
    series = {}
    for method in ("proposed", "additive", "direct_vector"):
        hits = [t["metrics"][method]["top5_hit"] for t in trials if t["metrics"][method]["pairs"]]
        series[method] = {
            "trials": len(hits),
            "top5_hit_rate": sum(hits) / len(hits) if hits else None,
            "scope": "finite measured trials; not a confidence estimate",
        }
    return trials, series


def _quality_summary(baselines, searches, methods, tolerance):
    """Select the smallest eligible payload using only validation losses."""
    threshold = baselines[0]["validation_loss"] + tolerance
    candidates = []
    families = {"uniform": [], **{method: [] for method in methods}}
    for row in [*baselines, *searches]:
        if row.get("status") == "infeasible":
            continue
        metrics = row.get("test", row)
        candidate = {
            "method": row["method"],
            "size_bytes": row["size_bytes"],
            "validation_loss": row["validation_loss"],
            "test_loss": metrics["loss"],
            "tokens_per_second": metrics["tokens_per_second"],
            "peak_vram_bytes": metrics["peak_vram_bytes"],
        }
        family = "uniform"
        if "budget_ratio" in row:
            candidate["budget_ratio"] = row["budget_ratio"]
            family = row["method"]
        families[family].append(candidate)
        candidates.append(candidate)

    per_method = {}
    for family, rows in families.items():
        eligible = [r for r in rows if r["validation_loss"] <= threshold]
        per_method[family] = {
            "evaluated_candidates": len(rows),
            "eligible_candidates": len(eligible),
            "selected": min(eligible, key=lambda x: (x["size_bytes"], x["validation_loss"]), default=None),
        }
    return {
        "reference": baselines[0]["method"],
        "maximum_nll_increase": tolerance,
        "selected": min(
            (r for r in candidates if r["validation_loss"] <= threshold),
            key=lambda r: r["size_bytes"],
            default=None,
        ),
        "per_method": per_method,
        "candidates": candidates,
        "scope": "minimum among evaluated grid points, not globally minimal size",
    }


def _package_versions():
    versions = {}
    for package in ("torch", "numpy", "scipy", "transformers", "datasets"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _run_experiment(config, out):
    logits_root = Path(config.get("logits_root", out / "logits"))
    logits_root.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    torch.set_num_threads(int(config.get("threads", 4)))
    start = time.perf_counter()
    print("Loading model", flush=True)
    model, tokenizer, model_meta = load_model(config)
    print("Preparing calibration/validation/test data", flush=True)
    data = prepare_data(config, tokenizer, out / "data")
    evaluator = Evaluator(model, config.get("batch_size", 1))
    quantizer = QuantizedModel(model, config.get("group_size", 128))
    search_config = config.get("search", {})
    names = _search_matrices(quantizer, search_config)
    write_json(
        out / "matrices.json",
        {
            "quantized": list(quantizer.names),
            "searched": names,
            "shapes": {n: list(t.shape) for n, t in quantizer.originals.items()},
        },
    )
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    baseline_label = {"float16": "FP16", "bfloat16": "BF16", "float32": "FP32"}.get(dtype, dtype)
    baselines = _evaluate_baselines(model, quantizer, evaluator, data, baseline_label, out)
    quantizer.set_config(dict.fromkeys(quantizer.names, 4))
    w4_config = dict(quantizer.config)
    w4_size = quantizer.model_bytes()
    print(f"Sensitivity: {len(names)} matrices", flush=True)
    sensitivity_before = evaluator.sweeps
    sensitivity_start = time.perf_counter()
    sensitivity = measure_sensitivity(
        quantizer,
        evaluator,
        data["calibration"],
        logits_root / "initial",
        names,
        config.get("max_cache_gb", 24),
    )
    shared_sweeps = evaluator.sweeps - sensitivity_before
    shared_seconds = time.perf_counter() - sensitivity_start
    write_json(out / "sensitivity.json", sensitivity)
    trials, series = _evaluate_pairs(
        config, data, tokenizer, quantizer, evaluator, sensitivity, names, w4_size, logits_root, out
    )
    methods = search_config.get("methods", ["additive", "direct_vector", "proposed"])
    ratios = search_config.get("budget_ratios", [1.0])
    searches = []
    budget_initialization_cache = {}
    for ratio in ratios:
        budget = int(w4_size * ratio)
        for method in methods:
            print(f"Search {method}, budget {ratio:.3f} x W4", flush=True)
            quantizer.set_config(w4_config)
            tag = f"{method}_budget_{ratio:.4f}"
            result = optimize(
                quantizer,
                evaluator,
                data["calibration"],
                data["validation"],
                out / tag,
                budget_bytes=budget,
                method=method,
                top_k=int(search_config.get("top_k", 5)),
                max_iterations=int(search_config.get("max_iterations", 3)),
                min_improvement=float(search_config.get("min_improvement", 1e-6)),
                names=names,
                max_cache_gb=config.get("max_cache_gb", 24),
                keep_logits=config.get("keep_logits", False),
                initial_sensitivity=sensitivity,
                logits_root=logits_root / tag,
                scoring_device=str(next(model.parameters()).device),
                bulk_scoring=bool(search_config.get("bulk_scoring", True)),
                budget_initialization_cache=budget_initialization_cache,
            )
            result["budget_ratio"] = ratio
            if result["status"] != "infeasible":
                result["test"] = evaluator.evaluate(data["test"]).to_dict()
                result["total_selection_sweeps"] = (
                    result["sweeps"]
                    + result["shared_sensitivity_sweeps"]
                    + result["shared_initialization_sweeps"]
                )
                result["total_selection_seconds"] = (
                    result["search_seconds"]
                    + (shared_seconds if result["shared_sensitivity_sweeps"] else 0)
                    + result["shared_initialization_seconds"]
                )
                export_ratios = config.get("export_budget_ratios", ratios)
                if method == "proposed" and config.get("export_model", True) and ratio in export_ratios:
                    path = out / tag / "model.aq.pt"
                    quantizer.export(path)
                    result["export_path"] = str(path)
                    result["serialized_bytes"] = path.stat().st_size
            searches.append(result)
            write_json(out / "searches.json", searches)
    quality = _quality_summary(baselines, searches, methods, float(config.get("quality_tolerance_nll", 0.1)))
    versions = _package_versions()
    results = {
        "model": model_meta,
        "config": config,
        "dataset_manifest": data["manifest"],
        "backend": quantizer.backend,
        "dtype": dtype,
        "versions": versions,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "baseline_label": baseline_label,
        "quantized_matrix_count": len(quantizer.names),
        "searched_matrix_count": len(names),
        "baselines": baselines,
        "pair_trials": trials,
        "pair_series": series,
        "searches": searches,
        "quality_constrained": quality,
        "shared_sensitivity_sweeps": shared_sweeps,
        "shared_sensitivity_seconds": shared_seconds,
        "total_sweeps": evaluator.sweeps,
        "forward_batches": evaluator.forward_batches,
        "wall_seconds": time.perf_counter() - start,
        "llama_cpp": {"status": "not_run_in_python_pipeline", "runner": "scripts/llama_cpp_benchmark.py"},
    }
    write_json(out / "results.json", results)
    write_csv(out / "baselines.csv", baselines)
    write_csv(out / "sensitivity.csv", sensitivity["variants"])
    for trial in trials:
        write_csv(out / f"pairs_trial_{trial['trial']:03d}.csv", trial["pairs"])
    print(f"Completed: {out / 'results.json'}", flush=True)
    return results


def run_experiment(config: dict, output_dir: str | Path) -> dict:
    """Run in a new output directory and record completion or failure on disk."""
    out = Path(output_dir)
    if (out / "results.json").exists():
        raise FileExistsError(f"Completed measurements exist in {out}. Choose a new output directory.")
    write_json(out / "run_status.json", {"status": "running"})
    try:
        result = _run_experiment(config, out)
    except Exception as error:
        write_json(
            out / "run_status.json",
            {
                "status": "failed",
                "exception": type(error).__name__,
                "message": str(error),
                "measurements_available": (out / "results.json").exists(),
            },
        )
        raise
    write_json(out / "run_status.json", {"status": "completed"})
    return result
