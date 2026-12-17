"""Sensitivity, exhaustive pair experiments and budgeted iterative search."""

from __future__ import annotations

import copy
import math
import shutil
import time
from pathlib import Path

from .artifacts import write_json
from .scoring import prediction_metrics, score_pair, score_pair_grid, score_direct_grid
from .evaluation import tensor_hash


def neighbors(bits):
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (3, 4, 5):
        raise ValueError("Sensitivity/search requires W3/W4/W5 bit assignments")
    return [b for b in (bits - 1, bits + 1) if b in (3, 4, 5)]


def _selected_names(quantizer, names):
    names = list(quantizer.names if names is None else names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Select a nonempty list of distinct matrix names")
    unknown = set(names) - set(quantizer.names)
    if unknown:
        raise ValueError(f"Unknown search matrices: {sorted(unknown)}")
    return names


def _check_budget(budget_bytes):
    if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes < 1:
        raise ValueError("budget_bytes must be a positive integer")


def measure_sensitivity(quantizer, evaluator, blocks, output_dir, names=None, max_cache_gb=24):
    names = _selected_names(quantizer, names)
    if not math.isfinite(max_cache_gb) or max_cache_gb <= 0:
        raise ValueError("max_cache_gb must be finite and positive")
    config = dict(quantizer.config)
    for name in names:
        neighbors(config[name])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = evaluator.evaluate(blocks, output_dir / "base.npy")
    import numpy as np

    shape = np.load(base.logits_path, mmap_mode="r").shape
    expected = (1 + sum(len(neighbors(config[n])) for n in names)) * shape[0] * shape[1] * 4
    free = shutil.disk_usage(output_dir).free
    if expected > max_cache_gb * 1024**3 or expected > free * 0.9:
        raise RuntimeError(
            f"Logit cache needs {expected / 1024**3:.2f} GiB; reduce calibration samples/matrices or raise max_cache_gb"
        )
    variants = []
    for index, name in enumerate(names):
        for bits in neighbors(config[name]):
            path = output_dir / f"matrix_{index:03d}_w{bits}.npy"
            with quantizer.temporary_config({name: bits}):
                result = evaluator.evaluate(blocks, path)
            variants.append(
                {
                    "name": name,
                    "from_bits": config[name],
                    "bits": bits,
                    "loss": result.loss,
                    "delta_loss": result.loss - base.loss,
                    "logits_path": result.logits_path,
                    "size_bytes": quantizer.model_bytes({name: bits}),
                }
            )
        if (index + 1) % 16 == 0 or index + 1 == len(names):
            print(
                f"Sensitivity progress: {index + 1}/{len(names)} matrices, {len(variants)} variants",
                flush=True,
            )
    result = {
        "config": config,
        "input_sha256": tensor_hash(blocks),
        "baseline": base.to_dict(),
        "variants": variants,
        "estimated_cache_bytes": expected,
    }
    write_json(output_dir / "sensitivity.json", result)
    return result


def rank_pairs(
    sensitivity,
    quantizer,
    targets,
    budget_bytes,
    method="proposed",
    names=None,
    scoring_device="cpu",
    bulk=False,
):
    """All directed down/up moves; matrix sizes may differ."""
    if method not in ("proposed", "additive", "direct_vector"):
        raise ValueError(f"Unknown ranking method {method}")
    if sensitivity["config"] != quantizer.config:
        raise ValueError("Sensitivity was measured at a different bit configuration")
    _check_budget(budget_bytes)
    selected = set(_selected_names(quantizer, names))
    variants = sensitivity["variants"]
    for variant in variants:
        name = variant["name"]
        if name not in quantizer.config or variant["from_bits"] != quantizer.config[name]:
            raise ValueError("Sensitivity variant has inconsistent matrix name or source bits")
        if variant["bits"] not in neighbors(variant["from_bits"]):
            raise ValueError("Sensitivity variant is not an allowed neighboring bit assignment")
    down = [v for v in variants if v["bits"] < v["from_bits"] and v["name"] in selected]
    up = [v for v in variants if v["bits"] > v["from_bits"] and v["name"] in selected]
    scores = None
    if bulk and down and up:
        if method == "additive":
            import numpy as np

            scores = {
                "additive": np.array(
                    [
                        [left["loss"] + right["loss"] - sensitivity["baseline"]["loss"] for right in up]
                        for left in down
                    ]
                )
            }
        elif method == "direct_vector":
            scores = score_direct_grid(
                sensitivity["baseline"]["logits_path"],
                [v["logits_path"] for v in down],
                [v["logits_path"] for v in up],
                device=scoring_device,
            )
        else:
            scores = score_pair_grid(
                sensitivity["baseline"]["logits_path"],
                [v["logits_path"] for v in down],
                [v["logits_path"] for v in up],
                targets,
                device=scoring_device,
                include_direct=False,
            )
    baseline_bytes = quantizer.model_bytes()
    rows = []
    for i, left in enumerate(down):
        for j, right in enumerate(up):
            if left["name"] == right["name"]:
                continue
            update = {left["name"]: left["bits"], right["name"]: right["bits"]}
            size = left["size_bytes"] + right["size_bytes"] - baseline_bytes
            if size > budget_bytes:
                continue
            if scores is None:
                score = score_pair(
                    sensitivity["baseline"]["logits_path"], left["logits_path"], right["logits_path"], targets
                ).to_dict()
            else:
                score = {k: float(v[i, j]) for k, v in scores.items()}
                if "proposed" in score:
                    score["predicted_nll"] = score["proposed"]
            rows.append(
                {"down": left["name"], "up": right["name"], "update": update, "size_bytes": size, **score}
            )
    return sorted(rows, key=lambda x: (x[method], x["down"], x["up"]))


def exhaustive_pairs(sensitivity, quantizer, evaluator, blocks, budget_bytes, names=None):
    if sensitivity.get("input_sha256") != tensor_hash(blocks):
        raise ValueError("Pair evaluation blocks differ from the sensitivity calibration blocks")
    begin = time.perf_counter()
    before = evaluator.sweeps
    rows = rank_pairs(sensitivity, quantizer, blocks[:, 1:].reshape(-1), budget_bytes, names=names)
    for row in rows:
        with quantizer.temporary_config(row["update"]):
            actual = evaluator.evaluate(blocks)
        row["actual_loss"] = actual.loss
        row["interaction_residual"] = actual.loss - row["additive"]
        row["prediction_residual"] = actual.loss - row["proposed"]
    return {
        "pairs": rows,
        "metrics": {m: prediction_metrics(rows, m) for m in ("additive", "direct_vector", "proposed")},
        "actual_pair_sweeps": evaluator.sweeps - before,
        "seconds": time.perf_counter() - begin,
    }


def optimize(
    quantizer,
    evaluator,
    calibration,
    validation,
    output_dir,
    *,
    budget_bytes,
    method="proposed",
    top_k=5,
    max_iterations=5,
    min_improvement=1e-6,
    names=None,
    max_cache_gb=24,
    keep_logits=False,
    initial_sensitivity=None,
    logits_root=None,
    scoring_device="cpu",
    bulk_scoring=False,
    budget_initialization_cache=None,
):
    """Recompute perturbations after each accepted change. Never consult test data.

    If W4 exceeds budget, greedily downgrade one matrix at a time using measured
    validation loss increase per byte saved, then run paired refinement.
    An optional process-local dictionary reuses this criterion-independent
    initialization for the same quantizer, inputs and budget. Reused work is
    reported separately so actual and standalone-equivalent costs remain clear.
    """
    _check_budget(budget_bytes)
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
        or isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 0
    ):
        raise ValueError("top_k must be a positive integer and max_iterations a nonnegative integer")
    if not math.isfinite(min_improvement) or min_improvement < 0:
        raise ValueError("min_improvement must be finite and nonnegative")
    if not math.isfinite(max_cache_gb) or max_cache_gb <= 0:
        raise ValueError("max_cache_gb must be finite and positive")
    if method not in ("proposed", "additive", "direct_vector"):
        raise ValueError(f"Unknown ranking method {method}")
    if budget_initialization_cache is not None and not isinstance(budget_initialization_cache, dict):
        raise ValueError("budget_initialization_cache must be a process-local dictionary or None")
    names = _selected_names(quantizer, names)
    if any(b not in (3, 4, 5) for b in quantizer.config.values()):
        raise ValueError("Initialize all quantizable matrices to W3/W4/W5 before search")
    if initial_sensitivity is not None and initial_sensitivity.get("input_sha256") != tensor_hash(
        calibration
    ):
        initial_sensitivity = None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started, before = time.perf_counter(), evaluator.sweeps
    minimum = dict(quantizer.config)
    minimum.update({n: 3 for n in names})
    if quantizer.model_bytes(minimum) > budget_bytes:
        return {
            "status": "infeasible",
            "minimum_bytes": quantizer.model_bytes(minimum),
            "budget_bytes": budget_bytes,
            "method": method,
            "sweeps": 0,
        }
    history = []
    reused_sensitivity_sweeps = 0
    reused_initialization = False
    shared_initialization_sweeps, shared_initialization_seconds = 0, 0.0
    current_loss = evaluator.evaluate(validation).loss
    initial_validation_loss = current_loss
    initialization_started, initialization_before = time.perf_counter(), evaluator.sweeps
    cache_key = None
    cached = None
    if budget_initialization_cache is not None and quantizer.model_bytes() > budget_bytes:
        # Retaining the object itself prevents identity collisions after garbage
        # collection. No cache key or entry is loaded from external artifacts.
        cache_key = (
            quantizer,
            tuple(sorted(quantizer.config.items())),
            budget_bytes,
            tensor_hash(validation),
            tuple(validation.shape),
            str(validation.dtype),
            tuple(names),
            quantizer.group_size,
            getattr(evaluator, "batch_size", None),
        )
        cached = budget_initialization_cache.get(cache_key)
        if cached is not None and cached["initial_validation_loss"] != initial_validation_loss:
            cached = None
    if cached is not None:
        quantizer.set_config(cached["config"])
        current_loss = cached["validation_loss"]
        history = copy.deepcopy(cached["history"])
        shared_initialization_sweeps = cached["sweeps"]
        shared_initialization_seconds = cached["seconds"]
        reused_initialization = True
        initial_sensitivity = None
        print(
            f"Budget initialization reused: {len(history)} steps, {shared_initialization_sweeps} shared sweeps, "
            f"size {quantizer.model_bytes()} <= target {budget_bytes} bytes",
            flush=True,
        )
    else:
        while quantizer.model_bytes() > budget_bytes:
            size = quantizer.model_bytes()
            candidates = []
            eligible_names = [name for name in names if quantizer.config[name] != 3]
            step = len(history) + 1
            print(
                f"Budget initialization step {step}: size {size} -> target {budget_bytes} bytes, "
                f"{len(eligible_names)} candidate matrices",
                flush=True,
            )
            for candidate_index, name in enumerate(eligible_names):
                update = {name: quantizer.config[name] - 1}
                saved = size - quantizer.model_bytes(update)
                if saved <= 0:
                    continue
                with quantizer.temporary_config(update):
                    loss = evaluator.evaluate(validation).loss
                candidates.append(((loss - current_loss) / saved, name, update, loss))
                if (candidate_index + 1) % 64 == 0 or candidate_index + 1 == len(eligible_names):
                    print(
                        f"Budget initialization step {step}: {candidate_index + 1}/{len(eligible_names)} candidates evaluated",
                        flush=True,
                    )
            if not candidates:
                raise RuntimeError("Budget cannot be reached with allowed quantization moves")
            _, _, update, current_loss = min(candidates, key=lambda c: (c[0], c[1]))
            quantizer.set_config(update)
            initial_sensitivity = None
            history.append(
                {
                    "stage": "budget_initialization",
                    "update": update,
                    "validation_loss": current_loss,
                    "size_bytes": quantizer.model_bytes(),
                }
            )
        if cache_key is not None:
            budget_initialization_cache[cache_key] = {
                "initial_validation_loss": initial_validation_loss,
                "config": dict(quantizer.config),
                "validation_loss": current_loss,
                "history": copy.deepcopy(history),
                "sweeps": evaluator.sweeps - initialization_before,
                "seconds": time.perf_counter() - initialization_started,
            }
    initialization_seconds = time.perf_counter() - initialization_started
    initialization_sweeps = evaluator.sweeps - initialization_before
    if cache_key is not None and not reused_initialization:
        budget_initialization_cache[cache_key]["seconds"] = initialization_seconds
    status = "max_iterations"
    for iteration in range(max_iterations):
        iteration_dir = Path(logits_root or output_dir / "logits") / f"iteration_{iteration:03d}"
        if (
            iteration == 0
            and initial_sensitivity is not None
            and initial_sensitivity["config"] == quantizer.config
        ):
            sensitivity = initial_sensitivity
            reused_sensitivity_sweeps = 1 + len(initial_sensitivity["variants"])
        else:
            sensitivity = measure_sensitivity(
                quantizer, evaluator, calibration, iteration_dir, names, max_cache_gb
            )
        ranking_started = time.perf_counter()
        ranked = rank_pairs(
            sensitivity,
            quantizer,
            calibration[:, 1:].reshape(-1),
            budget_bytes,
            method,
            names=names,
            scoring_device=scoring_device,
            bulk=bulk_scoring,
        )
        ranking_seconds = time.perf_counter() - ranking_started
        tested = []
        for candidate in ranked[:top_k]:
            with quantizer.temporary_config(candidate["update"]):
                actual = evaluator.evaluate(validation)
            tested.append({**candidate, "validation_loss": actual.loss})
        record = {
            "iteration": iteration,
            "candidates": len(ranked),
            "tested": tested,
            "validation_before": current_loss,
            "ranking_seconds": ranking_seconds,
        }
        if not tested:
            status = "no_feasible_pairs"
            record["accepted"] = False
        else:
            best = min(tested, key=lambda c: c["validation_loss"])
            record["accepted"] = best["validation_loss"] < current_loss - min_improvement
            if record["accepted"]:
                quantizer.set_config(best["update"])
                current_loss = best["validation_loss"]
                record["update"] = best["update"]
            else:
                status = "no_validation_improvement"
        history.append(record)
        write_json(output_dir / "history.json", history)
        if not keep_logits and iteration_dir.exists():
            shutil.rmtree(iteration_dir)
        if not record["accepted"]:
            break
    result = {
        "status": status,
        "method": method,
        "budget_bytes": budget_bytes,
        "size_bytes": quantizer.model_bytes(),
        "config": dict(quantizer.config),
        "validation_loss": current_loss,
        "history": history,
        "search_seconds": time.perf_counter() - started,
        "sweeps": evaluator.sweeps - before,
        "shared_sensitivity_sweeps": reused_sensitivity_sweeps,
        "reused_budget_initialization": reused_initialization,
        "budget_initialization_sweeps": initialization_sweeps,
        "budget_initialization_seconds": initialization_seconds,
        "shared_initialization_sweeps": shared_initialization_sweeps,
        "shared_initialization_seconds": shared_initialization_seconds,
    }
    write_json(output_dir / "search.json", result)
    return result
