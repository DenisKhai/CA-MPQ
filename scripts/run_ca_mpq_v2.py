#!/usr/bin/env python3
"""Run frozen-bank CA-MPQ enhancement selection, then separately unlock test.

Example: CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_ca_mpq_v2.py
         --dataset wikitext2 --phase search
The test phase is an explicit separate invocation requiring frozen selections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn.functional as F

from adaptive_quant.artifacts import file_sha256 as sha, write_json
from adaptive_quant.models import load_model
from adaptive_quant.evaluation import tensor_hash
from adaptive_quant.gptq_bank import load_bank
from adaptive_quant.endpoint_quantization import apply_int8_endpoints
from adaptive_quant.enhanced_search import (
    SearchEvaluator,
    scalar_sensitivity,
    optimize_bank,
    assignment_id,
    budget_seed,
    seed_scope,
)
from prepare_enhancement_data import verify_prepared

RATIOS = (1.0, 0.95, 0.90)
METHODS = ("additive", "ca", "adaptive_ca")
SOURCE_FILES = (
    "scripts/run_ca_mpq_v2.py",
    "adaptive_quant/enhanced_search.py",
    "adaptive_quant/gptq_bank.py",
    "scripts/prepare_enhancement_data.py",
    "adaptive_quant/artifacts.py",
    "adaptive_quant/endpoint_quantization.py",
)


def model_identity(metadata):
    return {
        key: metadata[key]
        for key in ("source_revision", "dtype", "attention_implementation", "parameter_count")
    }


def config_for(dataset):
    config = json.loads((ROOT / f"configs/llama2_7b_{dataset}.json").read_text())
    config["model"].update(device="cuda:0", name=str(ROOT / "models/llama2-7b"))
    return config


@torch.inference_mode()
def evaluate_blocks(model, blocks):
    losses = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for row in blocks:
        logits = model(input_ids=row[None, :-1].to(model.device), use_cache=False).logits[0]
        losses.append(float(F.cross_entropy(logits.float(), row[1:].to(model.device))))
    torch.cuda.synchronize()
    nll = float(np.mean(losses))
    return {
        "loss": nll,
        "perplexity": math.exp(nll),
        "block_losses": losses,
        "tokens": int(len(blocks) * (blocks.shape[1] - 1)),
        "seconds": time.perf_counter() - start,
    }


def search(args, model, data, manifest, metadata):
    output = args.output
    freeze_path = output / "frozen_selection.json"
    if freeze_path.exists():
        raise FileExistsError(
            "Selection is already frozen; preserve it and use a separate experiment directory"
        )
    registration = {
        "dataset": args.dataset,
        "model_identity": model_identity(metadata),
        "data_manifest_sha256": sha(args.data / "data_manifest.json"),
        "bank_manifest_sha256": sha(args.bank / "manifest.json"),
        "protocol_sha256": sha(ROOT / "docs/ca_mpq_v2_protocol.md"),
        "endpoint_addendum_sha256": sha(ROOT / "docs/ca_mpq_v2_endpoint_addendum.md"),
        "source_hashes": {name: sha(ROOT / name) for name in SOURCE_FILES},
        "settings": {
            "ratios": list(RATIOS),
            "methods": list(METHODS),
            "scope": 32,
            "scope_selection": "reachable seed actions; initial W4 deltas reversed for returns to W4",
            "iterations": 6,
            "pair_probes": 12,
            "actions_each_direction": 12,
            "min_improvement": 1e-5,
            "ridge": 1.0,
            "optimism": 1.0,
            "warmup": 4,
        },
    }
    prereg_path = output / "preregistration.json"
    if prereg_path.exists():
        previous = json.loads(prereg_path.read_text())
        if previous["registration"] != registration:
            raise ValueError(
                "Preregistered data, source, model or settings changed; use a new experiment directory"
            )
    else:
        write_json(
            prereg_path,
            {"registration": registration, "quality_evaluated_at_registration": False},
        )
    status = {
        "dataset": args.dataset,
        "phase": "selection",
        "status": "running",
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }

    def progress(update):
        status.update(update)
        write_json(output / "status.json", status)
        print(json.dumps(update), flush=True)

    fp16_path = output / "fp16_validation.json"
    if not fp16_path.exists():
        write_json(fp16_path, evaluate_blocks(model, data["validation"]))
    progress({"phase": "loading_bank"})
    bank = load_bank(model, args.bank, device="cuda:0")
    if bank.metadata["calibration_hash"] != tensor_hash(data["calibration"]):
        raise ValueError("GPTQ bank calibration differs from the frozen common calibration")
    write_json(output / "gptq_bank_manifest.json", bank.metadata)
    anchor_config = dict.fromkeys(bank.names, 4)
    # All caps remain tied to the ORIGINAL W4 + FP16-endpoint representation.
    anchor_payload = bank.model_bytes(anchor_config)
    baseline_path = output / "uniform_validation.json"
    baseline = {}
    for bits in (3, 4, 5):
        config = dict.fromkeys(bank.names, bits)
        bank.set_config(config)
        measured = evaluate_blocks(model, data["validation"])
        baseline[f"original_{bits}"] = {
            "method": f"GPTQ_bank_W{bits}",
            "endpoints_bits": 16,
            "payload_bytes": bank.model_bytes(config),
            "validation": measured,
            "config": config,
        }
    bank.set_config(anchor_config)
    bank = apply_int8_endpoints(bank, output / "endpoints")
    evaluator = SearchEvaluator(bank, data["search"], data["validation"], output)
    for bits in (3, 4, 5):
        config = dict.fromkeys(bank.names, bits)
        measured, _ = evaluator.measure(config, "validation")
        baseline[f"endpoints8_{bits}"] = {
            "method": f"GPTQ_bank_W{bits}+E8",
            "endpoints_bits": 8,
            "payload_bytes": bank.model_bytes(config),
            "validation": measured,
            "config": config,
        }
    write_json(baseline_path, baseline)
    initial_path = output / "global_sensitivity.json"
    if initial_path.exists():
        initial = json.loads(initial_path.read_text())
        if initial["config"] != anchor_config:
            raise ValueError("Initial sensitivity is not the common W4 anchor")
    else:
        progress({"phase": "global_sensitivity"})
        initial = scalar_sensitivity(bank, evaluator, anchor_config, bank.names, progress)
        write_json(initial_path, initial)
    scopes = {}
    for ratio in RATIOS:
        seed, _ = budget_seed(bank, initial, math.floor(anchor_payload * ratio))
        screening = seed_scope(initial, seed, 32)
        scopes[str(ratio)] = {**screening, "matrix_count": len(screening["names"]), "seed_config": seed}
    write_json(
        output / "search_scope.json",
        {
            "budgets": scopes,
            "selection": "alternating down/up delta per byte for actions reachable from each common seed; reversed W4 deltas are proxies only",
        },
    )
    selections = []
    for ratio in RATIOS:
        budget = math.floor(anchor_payload * ratio)
        scope = scopes[str(ratio)]["names"]
        for method in METHODS:
            directory = output / f"budget_{ratio:.2f}" / method
            existing = directory / "selection.json"
            if existing.exists():
                result = json.loads(existing.read_text())
                if result["budget_bytes"] != budget or result["search_scope"] != scope:
                    raise ValueError("Existing selection has incompatible experiment settings")
            else:
                result = optimize_bank(
                    bank,
                    evaluator,
                    initial,
                    scope,
                    directory,
                    budget=budget,
                    method=method,
                    max_iterations=6,
                    pair_budget=12,
                    top_actions=12,
                    min_improvement=1e-5,
                    progress=progress,
                )
            result = {
                **result,
                "budget_ratio": ratio,
                "selection_file": str(existing.relative_to(ROOT)),
                "selection_sha256": sha(existing),
                "endpoints_bits": 8,
            }
            selections.append(result)
    if any(sha(ROOT / name) != digest for name, digest in registration["source_hashes"].items()):
        raise ValueError("Source changed during selection")
    if sha(ROOT / "docs/ca_mpq_v2_protocol.md") != registration["protocol_sha256"]:
        raise ValueError("Protocol changed during selection")
    if sha(ROOT / "docs/ca_mpq_v2_endpoint_addendum.md") != registration["endpoint_addendum_sha256"]:
        raise ValueError("Endpoint addendum changed during selection")
    frozen = {
        "status": "frozen_before_test",
        "dataset": args.dataset,
        "preregistration_sha256": sha(prereg_path),
        "model": metadata,
        "data_manifest_sha256": sha(args.data / "data_manifest.json"),
        "bank_manifest_sha256": sha(args.bank / "manifest.json"),
        "source_hashes": {name: sha(ROOT / name) for name in SOURCE_FILES},
        "protocol_sha256": sha(ROOT / "docs/ca_mpq_v2_protocol.md"),
        "endpoint_addendum_sha256": registration["endpoint_addendum_sha256"],
        "endpoint_metadata_sha256": hashlib.sha256(
            json.dumps(bank.metadata, sort_keys=True).encode()
        ).hexdigest(),
        "anchor_payload_bytes": anchor_payload,
        "selections": selections,
        "uniform_validation": baseline,
        "greedy_seeds": [
            {
                "method": "greedy_seed",
                "budget_ratio": ratio,
                "endpoints_bits": 8,
                "config": next(s for s in selections if s["budget_ratio"] == ratio)["initial_config"],
                "validation": next(s for s in selections if s["budget_ratio"] == ratio)["initial_validation"],
                "payload_bytes": bank.model_bytes(
                    next(s for s in selections if s["budget_ratio"] == ratio)["initial_config"]
                ),
            }
            for ratio in RATIOS
        ],
        "validation_winners": {
            str(r): min(
                (x for x in selections if x["budget_ratio"] == r),
                key=lambda x: (x["validation"]["loss"], x["method"]),
            )["method"]
            for r in RATIOS
        },
        "test_access": "No test loss or test forward was used in selection",
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }
    write_json(freeze_path, frozen)
    progress({"status": "selection_frozen", "phase": "awaiting_separate_test_invocation"})


def paired_bootstrap(left, right, rows, seed=20261215, repetitions=2000):
    """Paired document bootstrap of NLL difference, preserving each document."""
    ids = list(dict.fromkeys(row["document_id"] for row in rows))
    indices = [np.array([i for i, row in enumerate(rows) if row["document_id"] == doc]) for doc in ids]
    delta = np.asarray(left) - np.asarray(right)
    sums = np.array([delta[index].sum() for index in indices])
    counts = np.array([len(index) for index in indices])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(repetitions, len(ids)))
    distribution = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return {
        "delta_nll": float(delta.mean()),
        "ci95_document_bootstrap": [float(low), float(high)],
        "relative_ppl_change_percent": float(100 * np.expm1(delta.mean())),
        "documents": len(ids),
        "repetitions": repetitions,
        "note": "Exploratory paired document bootstrap; multiple method/budget comparisons are not multiplicity-corrected.",
    }


def test(args, model, data, manifest, metadata):
    freeze_path = args.output / "frozen_selection.json"
    frozen = json.loads(freeze_path.read_text())
    if frozen["status"] != "frozen_before_test":
        raise ValueError("A completed pre-test selection is required")
    if model_identity(metadata) != model_identity(frozen["model"]):
        raise ValueError("Current model identity differs from frozen selection")
    if sha(args.output / "preregistration.json") != frozen["preregistration_sha256"]:
        raise ValueError("Pre-search registration changed")
    if sha(ROOT / "docs/ca_mpq_v2_protocol.md") != frozen["protocol_sha256"]:
        raise ValueError("Frozen protocol changed")
    if sha(ROOT / "docs/ca_mpq_v2_endpoint_addendum.md") != frozen["endpoint_addendum_sha256"]:
        raise ValueError("Frozen endpoint addendum changed")
    if frozen["data_manifest_sha256"] != sha(args.data / "data_manifest.json"):
        raise ValueError("Frozen data manifest changed")
    if frozen["bank_manifest_sha256"] != sha(args.bank / "manifest.json"):
        raise ValueError("Frozen candidate bank changed")
    for name, digest in frozen["source_hashes"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Selection source changed since test freeze: {name}")
    for selected in frozen["selections"]:
        if sha(ROOT / selected["selection_file"]) != selected["selection_sha256"]:
            raise ValueError("A selected configuration changed after freezing")
    result_path = args.output / "test_results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    fp16 = evaluate_blocks(model, data["test"])
    bank = load_bank(model, args.bank, device="cuda:0")
    rows = [
        {
            "method": "FP16",
            "budget_ratio": None,
            "payload_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "validation": json.loads((args.output / "fp16_validation.json").read_text()),
            "test": fp16,
        }
    ]
    cache = {}
    candidates = list(frozen["uniform_validation"].values()) + frozen["greedy_seeds"] + frozen["selections"]
    candidates.sort(key=lambda c: -c["endpoints_bits"])
    endpoint_bits = 16
    for candidate in candidates:
        config = candidate["config"]
        if candidate["endpoints_bits"] == 8 and endpoint_bits == 16:
            bank = apply_int8_endpoints(bank, args.output / "endpoints")
            endpoint_bits = 8
            endpoint_hash = hashlib.sha256(json.dumps(bank.metadata, sort_keys=True).encode()).hexdigest()
            if endpoint_hash != frozen["endpoint_metadata_sha256"]:
                raise ValueError("Frozen endpoint representation changed")
        if candidate["endpoints_bits"] != endpoint_bits:
            raise AssertionError("Endpoint phases must be ordered from original to W8")
        identity = str(endpoint_bits) + ":" + assignment_id(bank.names, config)
        if identity not in cache:
            bank.set_config(config)
            cache[identity] = evaluate_blocks(model, data["test"])
        rows.append(
            {
                "method": candidate["method"],
                "budget_ratio": candidate.get("budget_ratio"),
                "endpoints_bits": endpoint_bits,
                "payload_bytes": candidate["payload_bytes"],
                "validation": candidate["validation"],
                "test": cache[identity],
                "config_sha256": hashlib.sha256(identity.encode()).hexdigest(),
            }
        )
        print(
            json.dumps(
                {
                    "method": candidate["method"],
                    "budget_ratio": candidate.get("budget_ratio"),
                    "test_ppl": cache[identity]["perplexity"],
                }
            ),
            flush=True,
        )
    reference = next(row for row in rows if row["method"] == "GPTQ_bank_W4")
    comparisons = []
    for row in rows:
        if row["method"] not in METHODS:
            continue
        comparators = [
            reference,
            next(x for x in rows if x["method"] == "additive" and x["budget_ratio"] == row["budget_ratio"]),
        ]
        comparators.append(
            next(x for x in rows if x["method"] == "greedy_seed" and x["budget_ratio"] == row["budget_ratio"])
        )
        if row["method"] == "adaptive_ca":
            comparators.append(
                next(x for x in rows if x["method"] == "ca" and x["budget_ratio"] == row["budget_ratio"])
            )
        for comparator in comparators:
            if row is comparator:
                continue
            comparisons.append(
                {
                    "method": row["method"],
                    "budget_ratio": row["budget_ratio"],
                    "reference": comparator["method"],
                    "reference_fits_budget": comparator["payload_bytes"]
                    <= math.floor(frozen["anchor_payload_bytes"] * row["budget_ratio"]),
                    **paired_bootstrap(
                        row["test"]["block_losses"],
                        comparator["test"]["block_losses"],
                        manifest["splits"]["test"]["rows"],
                    ),
                }
            )
    result = {
        "status": "completed",
        "dataset": args.dataset,
        "frozen_selection_sha256": sha(freeze_path),
        "data_manifest_sha256": frozen["data_manifest_sha256"],
        "rows": rows,
        "comparisons": comparisons,
        "limitations": [
            "One calibration seed per corpus",
            "Search restricted to 32 preselected matrices",
            "Frozen W4-context GPTQ candidates, not a fresh mixed-bit sequential pass",
            "Endpoint W8 changes inputs relative to the GPTQ candidate preparation context",
            "FP16-dequantized evaluation; no native inference acceleration claim",
        ],
    }
    write_json(result_path, result)
    write_json(args.output / "status.json", {"status": "completed", "phase": "test_completed"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("wikitext2", "pg19"), required=True)
    parser.add_argument("--phase", choices=("search", "test"), required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.bank = args.bank or Path("/dev/shm/ca-mpq-v2") / args.dataset / "bank"
    args.data = args.data or ROOT / "data/ca_mpq_v2" / args.dataset
    args.output = args.output or ROOT / "results/ca_mpq_v2" / args.dataset
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(20261215)
    model, tokenizer, metadata = load_model(config_for(args.dataset))
    data, manifest = verify_prepared(args.data, tokenizer)
    if metadata["parameter_count"] != 6738415616:
        raise ValueError("Only the original Llama 2 7B is part of this experiment")
    if args.phase == "search":
        search(args, model, data, manifest, metadata)
    else:
        test(args, model, data, manifest, metadata)


if __name__ == "__main__":
    main()
