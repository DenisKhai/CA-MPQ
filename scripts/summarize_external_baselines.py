#!/usr/bin/env python3
"""Validate and combine completed external implementations under the common protocol."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/external_baselines"
SOURCES = {}
DATASETS = ("wikitext2", "pg19")


def read(relative):
    path = ROOT / relative
    raw = path.read_bytes()
    SOURCES[relative] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return json.loads(raw)


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_result(raw, original, dataset, method):
    assert raw["status"] == "completed", (method, dataset, "incomplete")
    assert raw["dataset"] == dataset
    assert raw["source"]["commit"] and raw["source"]["repository"]
    verification = raw["fp16_verification"]
    assert verification.get("passed") is True or verification.get("status") == "passed"
    if method == "gptq":
        assert raw["payload"]["all_224_exact_fp16_roundtrip"] is True
        assert raw["fixed_weights_unchanged"] is True
        assert (
            max(verification["validation_nll_abs_difference"], verification["test_nll_abs_difference"])
            <= 1e-6
        )
    else:
        assert raw["payload"]["all_integer_roundtrips_exact"] is True
        assert raw["payload"]["native_buffers_constructed"] is True
        assert max(abs(v) for v in verification["nll_differences"].values()) <= 1e-6
    for split in ("calibration", "validation", "test"):
        assert raw["token_hashes"][split] == original["dataset_manifest"]["splits"][split]["tensor_sha256"], (
            method,
            dataset,
            split,
        )
    for split, tokens in (("validation", 512), ("test", 2048)):
        metric = raw[split]
        assert metric["tokens"] == tokens
        assert finite(metric["loss"]) and finite(metric["perplexity"])
        assert math.isclose(math.exp(metric["loss"]), metric["perplexity"], rel_tol=1e-12)
    assert raw["parameters"]["bits"] == 4 and raw["parameters"]["group_size"] == 128
    assert isinstance(raw["payload"]["total_bytes"], int) and raw["payload"]["total_bytes"] > 0
    assert finite(raw["quantization_seconds"]) and raw["quantization_seconds"] > 0
    return raw


def main():
    external, rows, summaries = {}, [], {}
    for d in DATASETS:
        original = read(f"results/llama2_7b_{d}/results.json")
        bridge = read(f"results/llama_cpp/{d}/hf_equivalent.json")
        assert bridge["status"] == "completed" and bridge["variants"]["FP16"]["fp16_identity_verified"]
        for split in ("calibration", "validation", "test"):
            assert (
                bridge["input_hashes"][split]
                == original["dataset_manifest"]["splits"][split]["tensor_sha256"]
            )
        bases = {r["method"]: r for r in original["baselines"]}
        budget = bases["W4"]["size_bytes"]
        threshold = bases["FP16"]["validation_loss"] + 0.1
        dataset_rows = []

        def append(method, size, val, test, role, source, beta=None, seconds=None, representation=None):
            row = {
                "dataset": d,
                "method": method,
                "role": role,
                "budget_ratio": beta,
                "payload_bytes": size,
                "validation_nll": val,
                "test_ppl": test,
                "fits_w4_budget": size <= budget,
                "passes_validation_tolerance": val <= threshold,
                "preparation_seconds": seconds,
                "representation": representation,
                "source": source,
            }
            dataset_rows.append(row)

        for m in ("FP16", "W5", "W4", "W3"):
            b = bases[m]
            append(
                m,
                b["size_bytes"],
                b["validation_loss"],
                b["perplexity"],
                "reference",
                f"results/llama2_7b_{d}/results.json",
            )
        for s in original["searches"]:
            label = {"proposed": "CA-MPQ", "additive": "Additive-NLL", "direct_vector": "Direct-vector"}[
                s["method"]
            ]
            append(
                label,
                s["size_bytes"],
                s["validation_loss"],
                s["test"]["perplexity"],
                "our_method" if s["method"] == "proposed" else "ablation",
                f"results/llama2_7b_{d}/results.json",
                s["budget_ratio"],
                s["total_selection_seconds"],
                "packed RTN codes + FP32 scales + uint8 zeros + fixed weights",
            )
        external[d] = {}
        for m in ("gptq", "awq"):
            relative = f"results/external_baselines/{m}/{d}/results.json"
            raw = validate_result(read(relative), original, d, m)
            if m == "gptq":
                raw["weight_preparation_seconds"] = (
                    raw["quantization_seconds"] - raw["packing_and_verification_seconds"]
                )
                raw["packing_or_audit_seconds"] = raw["packing_and_verification_seconds"]
            else:
                raw["weight_preparation_seconds"] = (
                    raw["timings"]["awq_search_seconds"] + raw["timings"]["pseudo_quantization_seconds"]
                )
                raw["packing_or_audit_seconds"] = (
                    raw["timings"]["native_packing_seconds"]
                    + raw["timings"]["bridge_and_hash_verification_seconds"]
                )
            external[d][m] = raw
            append(
                m.upper(),
                raw["payload"]["total_bytes"],
                raw["validation"]["loss"],
                raw["test"]["perplexity"],
                "external_implementation",
                relative,
                seconds=raw["weight_preparation_seconds"],
                representation=raw["payload"].get("representation", raw["payload"].get("format")),
            )
        for m, label in (("Q4_K_M", "GGUF Q4_K_M"), ("automatic", "GGUF Automatic")):
            b = bridge["variants"][m]
            append(
                label,
                b["tensor_payload_bytes"],
                b["validation"]["loss"],
                b["test"]["perplexity"],
                "external_implementation",
                f"results/llama_cpp/{d}/hf_equivalent.json",
            )
        feasible = [r for r in dataset_rows if r["fits_w4_budget"] and r["role"] != "ablation"]
        # All selections use validation or size; test is reported after selection.
        best_validation = min(feasible, key=lambda r: r["validation_nll"])
        quality = [r for r in dataset_rows if r["passes_validation_tolerance"]]
        minimum = min(r["payload_bytes"] for r in quality)
        summaries[d] = {
            "w4_budget_bytes": budget,
            "validation_threshold": threshold,
            "best_validation_under_w4_budget": best_validation,
            "minimum_payload_with_validation_tolerance": minimum,
            "quality_constrained_ties": [r for r in quality if r["payload_bytes"] == minimum],
        }
        rows.extend(dataset_rows)

    result = {
        "status": "completed",
        "external": external,
        "rows": rows,
        "summaries": summaries,
        "sources": SOURCES,
        "scope": "Original Llama 2 7B; exact shared 512/512/2048 token protocol. Published methods use their author implementations; ablations are not external methods.",
        "limitations": [
            "Very small calibration; not reproduction of published full-benchmark results.",
            "GPTQ payload is a verified standardized packed representation, not a native checkpoint.",
            "Preparation times have different documented work scopes and one measurement.",
            "Native GPTQ/AWQ inference speed is not measured by FP16 quality evaluation.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (OUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
