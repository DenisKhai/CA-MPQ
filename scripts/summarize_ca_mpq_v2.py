#!/usr/bin/env python3
"""Validate and join completed v2 measurements, without loading a model."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from adaptive_quant.artifacts import file_sha256 as sha
from run_ca_mpq_v2 import paired_bootstrap
from prepare_enhancement_data import verify_prepared
from metrics import check, matches_source, quality_row, validate_metric

DATASETS = ("wikitext2", "pg19")
RATIOS = (1.0, 0.95, 0.90)
METHODS = ("additive", "ca", "adaptive_ca")
OUT = ROOT / "results/ca_mpq_v2"


def save_audit(audits):
    """Bind the checked measurements to both output formats for inference."""
    path = ROOT / "results/verification/ca_mpq_v2_comparison_audit.json"
    hashes = {"comparison_sha256": sha(OUT / "comparison.json"), "csv_sha256": sha(OUT / "comparison.csv")}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("status") == "passed" and all(previous.get(k) == v for k, v in hashes.items()):
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"status": "passed", **hashes, "datasets": audits}
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    sources, joined, audits = {}, {}, []

    def read(path):
        path = ROOT / path
        sources[str(path.relative_to(ROOT))] = {"sha256": sha(path), "bytes": path.stat().st_size}
        return json.loads(path.read_text())

    def verify_hash(path, expected):
        check(matches_source(ROOT, path, expected), f"Changed source/artifact: {path}")

    for dataset in DATASETS:
        folder = Path("results/ca_mpq_v2") / dataset
        raw = read(folder / "test_results.json")
        frozen = read(folder / "frozen_selection.json")
        data = read(Path("data/ca_mpq_v2") / dataset / "data_manifest.json")
        verify_prepared(ROOT / "data/ca_mpq_v2" / dataset)
        endpoint = read(folder / "endpoints/manifest.json")
        bank = read(folder / "gptq_bank_manifest.json")
        scope_ledger = read(folder / "search_scope.json")
        bank_audit = read(Path("results/verification") / f"gptq_bank_v2_{dataset}.json")
        exported = read(folder / "export/manifest.json")
        export_check = read(Path("results/verification") / f"ca_mpq_v2_export_{dataset}.json")
        awq = read(folder / "awq/test_results.json")
        awq_frozen = read(folder / "awq/frozen_awq.json")
        awq_payload = read(folder / "awq/payload.json")
        automatic = read(folder / "automatic/test_results.json")
        auto_frozen = read(folder / "automatic/frozen_automatic.json")
        for result in (raw, awq, automatic):
            check(result["status"] == "completed" and result["dataset"] == dataset, "Incomplete result")
            verify_hash(
                Path("data/ca_mpq_v2") / dataset / "data_manifest.json", result["data_manifest_sha256"]
            )
        verify_hash(folder / "frozen_selection.json", raw["frozen_selection_sha256"])
        verify_hash(folder / "gptq_bank_manifest.json", frozen["bank_manifest_sha256"])
        verify_hash(folder / "preregistration.json", frozen["preregistration_sha256"])
        verify_hash("docs/ca_mpq_v2_protocol.md", frozen["protocol_sha256"])
        verify_hash("docs/ca_mpq_v2_endpoint_addendum.md", frozen["endpoint_addendum_sha256"])
        for name, digest in frozen["source_hashes"].items():
            verify_hash(name, digest)
        for selected in frozen["selections"]:
            verify_hash(selected["selection_file"], selected["selection_sha256"])
        for result, name, key in (
            (awq, "awq/frozen_awq.json", "frozen_awq_sha256"),
            (automatic, "automatic/frozen_automatic.json", "frozen_automatic_sha256"),
        ):
            verify_hash(folder / name, result[key])
            verify_hash(folder / "frozen_selection.json", result["experiment_freeze_sha256"])
        check(frozen["anchor_payload_bytes"] == 4015792128, "Unexpected W4 budget anchor")
        check(
            bank_audit["status"] == "passed" and bank_audit["candidate_files_checked"] == 672,
            "Candidate bank audit incomplete",
        )
        verify_hash(folder / "gptq_bank_manifest.json", bank_audit["manifest_sha256"])
        check(
            exported["status"] == "completed"
            and exported["all_exported_tensors_cpu_reconstructed_and_hash_verified"],
            "Packed export CPU audit failed",
        )
        check(
            export_check["status"] == "passed"
            and export_check["all_exported_weight_hashes_verified"]
            and not export_check["original_weight_files_opened"]
            and not export_check["temporary_bank_opened"],
            "Independent export reload failed",
        )
        verify_hash(folder / "export/manifest.json", export_check["export_manifest_sha256"])
        verify_hash(folder / "frozen_selection.json", export_check["frozen_selection_sha256"])
        verify_hash(
            Path("data/ca_mpq_v2") / dataset / "data_manifest.json", export_check["data_manifest_sha256"]
        )
        exported_selection = next(
            row
            for row in frozen["selections"]
            if row["method"] == "adaptive_ca" and row["budget_ratio"] == 1.0
        )
        check(
            exported["config"] == exported_selection["config"]
            and exported["payload_bytes"]
            == export_check["payload_bytes"]
            == exported_selection["payload_bytes"],
            "Export differs from predetermined frozen selection",
        )
        validate_metric(export_check["measured_validation"], 16, dataset + "/export validation")
        check(
            np.max(
                np.abs(
                    np.asarray(export_check["measured_validation"]["block_losses"])
                    - exported_selection["validation"]["block_losses"]
                )
            )
            <= 2e-6,
            "Export validation differs",
        )
        check(
            bank["calibration_hash"] == data["splits"]["calibration"]["tensor_sha256"],
            "Bank calibration mismatch",
        )
        check(
            endpoint["saved_bytes"] == 251904000 and endpoint["packed_endpoint_bytes"] == 272384000,
            "Endpoint payload does not match the preregistered representation",
        )
        check(awq_frozen["native_reload_verification"]["per_block_losses_identical"], "AWQ reload identity")
        check(auto_frozen["fp16_bridge_per_block_validation_identity"], "Automatic FP16 identity")
        expected_hashes = {split: entry["tensor_sha256"] for split, entry in data["splits"].items()}
        check(
            awq_frozen["token_hashes"] == auto_frozen["token_hashes"] == expected_hashes,
            "External token hashes differ",
        )
        check(len(raw["rows"]) == 19 and len(frozen["selections"]) == 9, "Main coverage incomplete")
        check(
            {(s["method"], s["budget_ratio"]) for s in frozen["selections"]}
            == {(method, ratio) for method in METHODS for ratio in RATIOS},
            "Main search grid incomplete",
        )
        check(
            len(automatic["variants"]) == 3
            and {row["budget_ratio"] for row in automatic["variants"]} == set(RATIOS),
            "Automatic coverage incomplete",
        )
        verify_hash(folder / "awq/payload.json", awq_frozen["payload_sha256"])
        awq_bytes = sum(sum(buffer["bytes"] for buffer in row["buffers"]) for row in awq_payload["matrices"])
        awq_bytes += sum(row["bytes"] for row in awq_payload["fixed_parameters"])
        check(
            awq_bytes == awq_payload["total_bytes"] == awq_frozen["payload_bytes"] == awq["payload_bytes"],
            "AWQ payload sum",
        )
        check(
            awq["validation"]["block_losses"] == awq_frozen["validation"]["block_losses"],
            "Frozen AWQ validation changed",
        )
        for row in automatic["variants"]:
            previous = next(
                value for value in auto_frozen["variants"] if value["budget_ratio"] == row["budget_ratio"]
            )
            check(row["bridge"] == previous["bridge"], "Frozen Automatic representation changed")
            check(
                sum(tensor["payload_bytes"] for tensor in row["bridge"]["tensor_mapping"])
                == row["payload_bytes"]
                == previous["payload_bytes"],
                "Automatic payload sum",
            )
            check(
                row["validation"]["block_losses"] == previous["validation"]["block_losses"],
                "Frozen Automatic validation changed",
            )
        for external_row in [awq] + automatic["variants"]:
            for split in ("validation", "test"):
                for key in ("input_tensor_sha256", "target_tensor_sha256"):
                    check(
                        external_row[split][key] == data["splits"][split][key],
                        "External exact input/target mismatch",
                    )
        for candidate in (
            list(frozen["uniform_validation"].values()) + frozen["greedy_seeds"] + frozen["selections"]
        ):
            measured = next(
                row
                for row in raw["rows"]
                if row["method"] == candidate["method"]
                and row.get("budget_ratio") == candidate.get("budget_ratio")
            )
            calculated = bank["fixed_weight_bytes"] - (
                endpoint["saved_bytes"] if candidate["endpoints_bits"] == 8 else 0
            )
            calculated += sum(
                bank["matrices"][name][str(bit)]["payload_bytes"] for name, bit in candidate["config"].items()
            )
            check(
                calculated == candidate["payload_bytes"] == measured["payload_bytes"],
                "Main actual payload sum",
            )
        rows = [dict(row) for row in raw["rows"]]
        rows += [
            {
                "method": "AWQ_W4_G128",
                "budget_ratio": None,
                "payload_bytes": awq["payload_bytes"],
                "validation": awq["validation"],
                "test": awq["test"],
            }
        ]
        rows += [dict(row) for row in automatic["variants"]]
        check(len(rows) == 23, "Joined coverage incomplete")
        for row in rows:
            validate_metric(row["validation"], 16, dataset + "/" + row["method"] + "/validation")
            validate_metric(row["test"], 64, dataset + "/" + row["method"] + "/test")
            check(isinstance(row["payload_bytes"], int) and row["payload_bytes"] > 0, "Invalid payload")
            if row.get("budget_ratio") is not None:
                check(row["payload_bytes"] <= math.floor(4015792128 * row["budget_ratio"]), "Budget exceeded")
        fp16 = next(row for row in rows if row["method"] == "FP16")
        for other in (awq["fp16_test"], automatic["fp16_test"]):
            validate_metric(other, 64, dataset + "/external FP16")
            check(
                np.max(np.abs(np.asarray(other["block_losses"]) - fp16["test"]["block_losses"])) < 2e-6,
                "External FP16 evaluator differs from the common model",
            )

        def find(method, ratio=None):
            matches = [row for row in rows if row["method"] == method and row.get("budget_ratio") == ratio]
            check(len(matches) == 1, f"Ambiguous row: {dataset}/{method}/{ratio}")
            return matches[0]

        selections = []
        for selected in frozen["selections"]:
            row = find(selected["method"], selected["budget_ratio"])
            screening = scope_ledger["budgets"][str(selected["budget_ratio"])]
            check(
                screening["names"] == selected["search_scope"] and len(screening["names"]) == 32,
                "Methods do not share the frozen budget scope",
            )
            check(
                screening["seed_config"] == selected["initial_config"], "Methods do not share the budget seed"
            )
            check(row["payload_bytes"] == selected["payload_bytes"], "Frozen payload mismatch")
            check(row["validation"] == selected["validation"], "Frozen validation mismatch")
            counts = {
                str(bit): sum(value == bit for value in selected["config"].values()) for bit in (3, 4, 5)
            }
            check(sum(counts.values()) == 224, "Incorrect matrix count")
            weight_counts = {
                str(bit): sum(
                    math.prod(bank["matrices"][name][str(bit)]["shape"])
                    for name, value in selected["config"].items()
                    if value == bit
                )
                for bit in (3, 4, 5)
            }
            weighted_bits = sum(int(bit) * count for bit, count in weight_counts.items()) / sum(
                weight_counts.values()
            )
            selections.append(
                {
                    **selected,
                    "matrix_bit_counts": counts,
                    "body_weight_counts": weight_counts,
                    "body_weighted_mean_bits": weighted_bits,
                }
            )
        comparisons = []
        for ratio in RATIOS:
            candidate = find("adaptive_ca", ratio)
            for reference in (
                find("GPTQ_bank_W4"),
                find("AWQ_W4_G128"),
                find("GGUF_Automatic", ratio),
                find("greedy_seed", ratio),
                find("additive", ratio),
                find("ca", ratio),
            ):
                comparisons.append(
                    {
                        "method": "adaptive_ca",
                        "budget_ratio": ratio,
                        "reference": reference["method"],
                        "reference_budget_ratio": reference.get("budget_ratio"),
                        "candidate_payload_bytes": candidate["payload_bytes"],
                        "reference_payload_bytes": reference["payload_bytes"],
                        "reference_fits_budget": reference["payload_bytes"] <= math.floor(4015792128 * ratio),
                        "ppl_difference": candidate["test"]["perplexity"] - reference["test"]["perplexity"],
                        "size_change_percent": 100
                        * (candidate["payload_bytes"] / reference["payload_bytes"] - 1),
                        **paired_bootstrap(
                            candidate["test"]["block_losses"],
                            reference["test"]["block_losses"],
                            data["splits"]["test"]["rows"],
                        ),
                    }
                )
        diagnostics = []
        for selected in selections:
            directory = (ROOT / selected["selection_file"]).parent
            probes = []
            for path in sorted(directory.glob("iteration_*.json")):
                iteration = read(path.relative_to(ROOT))
                check(len(iteration["probes"]) <= 12, "Pair budget exceeded")
                check(
                    len({p["index"] for p in iteration["probes"]}) == len(iteration["probes"]),
                    "Repeated pair",
                )
                probes += iteration["probes"]
            actual = np.array([p["actual_search"]["loss"] for p in probes])
            additive_errors = np.array([p["pair"]["additive"] for p in probes]) - actual
            entry = {
                "method": selected["method"],
                "budget_ratio": selected["budget_ratio"],
                "probes": len(probes),
                "sample": "Adaptively selected pairs; not an unbiased full-pool ranking evaluation",
                "additive_MAE_on_own_probes": float(np.abs(additive_errors).mean()) if probes else None,
            }
            if probes and all("ca" in p["pair"] for p in probes):
                entry["ca_MAE_on_own_probes"] = float(
                    np.mean([abs(p["pair"]["ca"] - p["actual_search"]["loss"]) for p in probes])
                )
                adaptive = [p for p in probes if p["phase"] == "adaptive"]
                entry["adaptive_prediction_count"] = len(adaptive)
                entry["online_residual_prediction_MAE"] = (
                    float(np.mean([abs(p["predicted"] - p["actual_search"]["loss"]) for p in adaptive]))
                    if adaptive
                    else None
                )
                entry["online_additive_prediction_MAE"] = (
                    float(
                        np.mean([abs(p["pair"]["additive"] - p["actual_search"]["loss"]) for p in adaptive])
                    )
                    if adaptive
                    else None
                )
                entry["online_ca_prediction_MAE"] = (
                    float(np.mean([abs(p["pair"]["ca"] - p["actual_search"]["loss"]) for p in adaptive]))
                    if adaptive
                    else None
                )
            diagnostics.append(entry)
        joined[dataset] = {
            "rows": rows,
            "selections": selections,
            "comparisons": comparisons,
            "diagnostics": diagnostics,
            "validation_winners": frozen["validation_winners"],
            "data_counts": {
                split: {
                    "blocks": len(entry["rows"]),
                    "tokens": len(entry["rows"]) * 512,
                    "documents": len({row["document_id"] for row in entry["rows"]}),
                }
                for split, entry in data["splits"].items()
            },
            "endpoint": endpoint,
            "bank_preparation": {
                key: value
                for key, value in bank.items()
                if key not in ("matrices", "fixed_manifest", "names")
            },
            "awq_preparation": {
                "timings": awq_frozen["timings"],
                "seconds": awq_frozen["quantization_seconds"],
            },
            "automatic_preparation": automatic["timings"],
            "automatic_calibration_caveat": automatic["calibration_caveat"],
        }
        joined[dataset]["export_verification"] = {
            key: export_check[key]
            for key in (
                "payload_bytes",
                "per_block_losses_identical",
                "max_absolute_per_block_nll_delta",
                "validation_tokens",
            )
        }
        audits.append(
            {
                "dataset": dataset,
                "status": "passed",
                "rows_checked": len(rows),
                "selection_count": len(selections),
                "main_and_external_FP16_identity": True,
            }
        )
    result = {
        "status": "completed",
        "experiment": "CA-MPQ+ / frozen GPTQ candidates and adaptive measured residual",
        "datasets": joined,
        "audit": audits,
        "sources": sources,
        "limitations": [
            "One calibration/search seed per corpus; finite document samples",
            "Exploratory paired document bootstrap without multiplicity correction",
            "W4-context GPTQ candidates; shared W8 endpoints change that context",
            "Native llama.cpp calibration has different retokenization/BOS/boundaries",
            "Search limited to 32 matrices after global scalar preselection",
            "Shared GPU/host preparation times, not isolated runtime benchmarks",
            "FP16-dequantized quality evaluation; no native inference acceleration claim",
        ],
    }
    (OUT / "comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    quality = [quality_row(dataset, row) for dataset, entry in joined.items() for row in entry["rows"]]
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=quality[0].keys())
        writer.writeheader()
        writer.writerows(quality)
    save_audit(audits)
    print(json.dumps({"status": "completed", "audit": audits, "output": str(OUT / "comparison.json")}))


if __name__ == "__main__":
    main()
