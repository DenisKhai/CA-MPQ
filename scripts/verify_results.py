#!/usr/bin/env python3
"""Verify saved CA-MPQ+ measurements using only the Python standard library."""

import csv
import json
import math
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path

if __package__:
    from .metrics import check, quality_row, validate_metric
    from .summarize_inference import SERIES, summarize
else:
    from metrics import check, quality_row, validate_metric
    from summarize_inference import SERIES, summarize


RATIOS = (1.0, 0.95, 0.90)
METHODS = ("additive", "ca", "adaptive_ca")
# Projection order used for the configuration identifier in the Llama 2 7B bank.
PROJECTIONS = (
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
)
WEIGHTS = {
    f"model.layers.{layer}.{name}": 4096 * (11008 if name.startswith("mlp.") else 4096)
    for layer in range(32)
    for name in PROJECTIONS
}


def verify_csv(path: Path, expected_rows):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        check(rows.fieldnames == list(expected_rows[0]), f"{path}: unexpected columns")
        for line, expected in enumerate(expected_rows, start=2):
            fields = {k: "" if v is None else str(v) for k, v in expected.items()}
            check(next(rows, None) == fields, f"{path}:{line}: values differ from measurements")
        check(next(rows, None) is None, f"{path}: unexpected extra rows")


def verify_assignment(config, row, w4_bytes):
    """Check all 224 projections against the evaluated layout and the G128 byte budget."""
    check(config.keys() == WEIGHTS.keys(), "Incorrect Llama 2 projection set")
    check(all(type(b) is int and b in (3, 4, 5) for b in config.values()), "Invalid bit width")
    check(row["endpoints_bits"] == 8, "Missing W8 endpoints")
    identity = "8:" + "".join(str(config[name]) for name in WEIGHTS)
    check(sha256(identity.encode()).hexdigest() == row["config_sha256"], "Tested layout changed")

    counts = {str(b): 0 for b in (3, 4, 5)}
    weights = counts.copy()
    for name, bits in config.items():
        counts[str(bits)] += 1
        weights[str(bits)] += WEIGHTS[name]
    # Group sizes, scales and zero points are fixed. Only the packed codes change.
    expected = w4_bytes + (weights["5"] - weights["3"]) // 8
    check(row["payload_bytes"] == expected, "Size disagrees with bit assignment")
    return counts, weights


def verify_comparisons(comparisons, rows):
    references = ("GPTQ_bank_W4", "AWQ_W4_G128", "GGUF_Automatic", "greedy_seed", "additive", "ca")
    expected = set(product(references, RATIOS))
    for item in comparisons:
        key = item["reference"], item["budget_ratio"]
        check(item["method"] == "adaptive_ca" and key in expected, f"Unexpected comparison: {key}")
        expected.remove(key)
        candidate = rows["adaptive_ca", item["budget_ratio"]]
        reference = rows[item["reference"], item["reference_budget_ratio"]]
        check(item["reference_budget_ratio"] in (None, item["budget_ratio"]), "Different budgets")
        check(item["candidate_payload_bytes"] == candidate["payload_bytes"], "Wrong candidate size")
        check(item["reference_payload_bytes"] == reference["payload_bytes"], "Wrong reference size")
        for field, metric in (("delta_nll", "loss"), ("ppl_difference", "perplexity")):
            delta = candidate["test"][metric] - reference["test"][metric]
            check(abs(item[field] - delta) < 1e-10, f"Incorrect {field}: {key}")
    check(not expected, "Incomplete method comparisons")


def verify_dataset(dataset, entry):
    rows = entry["rows"]
    by_key = {(r["method"], r.get("budget_ratio")): r for r in rows}
    check(len(by_key) == len(rows) == 23, f"{dataset}: unexpected measurement count")
    sizes = entry["bank_preparation"]["total_payload_by_uniform_bits"]
    anchor = sizes["4"]
    saved = entry["endpoint"]["saved_bytes"]
    for bit, size in sizes.items():
        method = f"GPTQ_bank_W{bit}"
        check(by_key[method, None]["payload_bytes"] == size, f"{dataset}: {method} size")
        check(by_key[method + "+E8", None]["payload_bytes"] == size - saved, f"{dataset}: W8 size")

    for (method, ratio), row in by_key.items():
        label = f"{dataset}/{method}/{ratio}"
        size = row["payload_bytes"]
        check(type(size) is int and size > 0, f"{label}: invalid payload size")
        if ratio is not None:
            check(ratio in RATIOS and size <= math.floor(anchor * ratio), f"{label}: budget exceeded")
        for split, blocks in (("validation", 16), ("test", 64)):
            validate_metric(row[split], blocks, f"{label}/{split}")

    grid = set(product(METHODS, RATIOS))
    for selected in entry["selections"]:
        ratio = selected["budget_ratio"]
        key = selected["method"], ratio
        check(key in grid, f"{dataset}: unexpected or repeated selection {key}")
        grid.remove(key)
        row = by_key[key]
        seed = by_key["greedy_seed", ratio]
        verify_assignment(selected["initial_config"], seed, anchor - saved)
        counts, weights = verify_assignment(selected["config"], row, anchor - saved)
        check(counts == selected["matrix_bit_counts"], f"{dataset}: matrix count")
        check(weights == selected["body_weight_counts"], f"{dataset}: parameter count")
        mean_bits = sum(int(b) * count for b, count in weights.items()) / sum(weights.values())
        check(abs(mean_bits - selected["body_weighted_mean_bits"]) < 1e-10, f"{dataset}: mean bits")
        check(selected["budget_bytes"] == math.floor(anchor * ratio), f"{dataset}: budget")
        check(row["payload_bytes"] == selected["payload_bytes"], f"{dataset}: size mismatch")
        check(row["validation"] == selected["validation"], f"{dataset}: validation mismatch")
        check(seed["validation"] == selected["initial_validation"], f"{dataset}: initial validation")
    check(not grid, f"{dataset}: incomplete grid")
    verify_comparisons(entry["comparisons"], by_key)
    exported = entry["export_verification"]
    check(exported["payload_bytes"] == by_key["adaptive_ca", 1.0]["payload_bytes"], "Wrong export size")
    check(exported["per_block_losses_identical"] and exported["validation_tokens"] == 8192, "Export mismatch")


def verify():
    comparison = json.loads((SERIES / "comparison.json").read_text(encoding="utf-8"))
    check(comparison["status"] == "completed", "Incomplete comparison")
    datasets = comparison["datasets"]
    check(set(datasets) == {"wikitext2", "pg19"}, "Unexpected dataset coverage")
    quality = []
    for name, entry in datasets.items():
        verify_dataset(name, entry)
        quality.extend(quality_row(name, row) for row in entry["rows"])
    verify_csv(SERIES / "comparison.csv", quality)

    timings, _, _ = summarize(archived=True)
    verify_csv(SERIES / "inference/speed.csv", timings)
    print(f"OK: {len(quality)} quality rows, {len(timings)} paired timing rows.")


if __name__ == "__main__":
    try:
        verify()
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        sys.exit(f"Verification failed: {error}")
