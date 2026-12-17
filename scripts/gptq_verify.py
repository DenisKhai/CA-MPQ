#!/usr/bin/env python3
"""Verify completed GPTQ provenance, common evaluation, and payload manifests.

This verifies the recorded packing assertions and hashes; it does not pretend
that the discarded packed tensors are replayed or a native checkpoint exists.
"""

import json
import math
import subprocess

import torch

from gptq_baseline import ROOT, UPSTREAM, PINNED_COMMIT, tensor_hash
from adaptive_quant.artifacts import file_sha256 as sha256_file, write_json
from metrics import matches_source


def verify(corpus):
    base = ROOT / f"results/external_baselines/gptq/{corpus}"
    path = base / "results.json"
    manifest_path = base / "packed_matrix_manifest.json"
    result = json.loads(path.read_text())
    manifest = json.loads(manifest_path.read_text())
    status = json.loads((base / "run_status.json").read_text())
    original = ROOT / f"results/llama2_7b_{corpus}"
    baselines = json.loads((original / "baselines.json").read_text())
    fp16 = next(row for row in baselines if row["method"] == "FP16")
    w4 = next(row for row in baselines if row["method"] == "W4")
    checks = {}
    checks["completed"] = result["status"] == status["status"] == "completed"
    checks["dataset"] = result["dataset"] == corpus
    checks["upstream_commit"] = result["source"]["commit"] == PINNED_COMMIT
    checks["upstream_file_hashes"] = all(
        sha256_file(UPSTREAM / filename) == expected
        for filename, expected in result["source"]["source_hashes"].items()
    )
    checks["adapter_hash"] = matches_source(
        ROOT, "scripts/gptq_baseline.py", result["source"]["adapter_sha256"]
    )
    checks["same_224_matrix_names"] = (
        set(manifest) == set(json.loads((original / "matrices.json").read_text())["quantized"])
        and len(manifest) == 224
    )
    checks["all_runtime_packed_roundtrips_exact"] = all(
        record["exact_fp16_roundtrip"] for record in manifest.values()
    )
    checks["complete_sha256_records"] = all(
        len(record[key]) == 64
        for record in manifest.values()
        for key in ("codes_sha256", "scales_sha256", "zero_points_sha256", "dequantized_fp16_sha256")
    )
    for split, expected in (("calibration", 4), ("validation", 4), ("test", 16)):
        blocks = torch.load(original / "data" / f"{split}.pt", weights_only=True)
        checks[f"{split}_token_hash"] = tensor_hash(blocks) == result["token_hashes"][split]
        checks[f"{split}_shape"] = list(blocks.shape) == [expected, 129]
    for split, key, tokens in (("validation", "validation_loss", 512), ("test", "loss", 2048)):
        actual = result["fp16_verification"]["measured"][split]["loss"]
        checks[f"{split}_fp16_identity"] = abs(actual - fp16[key]) <= 1e-6
        checks[f"{split}_finite_evaluation"] = (
            math.isfinite(result[split]["loss"])
            and math.isclose(math.exp(result[split]["loss"]), result[split]["perplexity"], rel_tol=1e-12)
            and result[split]["tokens"] == tokens
        )
    payload = result["payload"]
    for key in ("codes_bytes", "scales_bytes", "zero_points_bytes", "g_idx_bytes"):
        checks[f"{key}_sum"] = payload[key] == sum(record[key] for record in manifest.values())
    checks["matrix_byte_counts"] = all(
        record["codes_bytes"] == math.prod(record["shape"]) // 2
        and record["scales_bytes"] == math.prod(record["shape"]) // 128 * 4
        and record["zero_points_bytes"] == math.prod(record["shape"]) // 128
        and record["g_idx_bytes"] == 0
        and record["total_bytes"]
        == sum(record[key] for key in ("codes_bytes", "scales_bytes", "zero_points_bytes", "g_idx_bytes"))
        for record in manifest.values()
    )
    fixed_bytes = sum(record["bytes"] for record in result["fixed_weights_manifest"].values())
    checks["fixed_bytes_included"] = fixed_bytes == payload["fixed_weights_bytes"]
    checks["payload_total"] = payload["total_bytes"] == fixed_bytes + sum(
        record["total_bytes"] for record in manifest.values()
    )
    checks["same_payload_as_uniform_w4"] = payload["total_bytes"] == w4["size_bytes"]
    checks["standardized_not_native"] = (
        payload["native_gptq_checkpoint"] is False
        and payload["checkpoint_saved"] is False
        and payload["container_overhead_included"] is False
    )
    checks["time_scope_consistent"] = (
        result["quantization_seconds"]
        >= result["packing_and_verification_seconds"] + result["upstream_fasterquant_seconds"]
    )
    checks["same_resident_parameter_bytes"] = (
        result["resident_parameter_bytes"] == fp16["resident_parameter_bytes"]
    )
    checks["fixed_weights_recorded_unchanged"] = result["fixed_weights_unchanged"] is True
    checks["gptq_configuration"] = all(
        result["parameters"][key] == value
        for key, value in {
            "bits": 4,
            "group_size": 128,
            "block_size": 128,
            "damp_percent": 0.01,
            "act_order": True,
            "static_groups": True,
            "true_sequential": True,
            "symmetric": False,
            "mse": False,
            "quantized_matrices": 224,
        }.items()
    )
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "result_sha256": sha256_file(path),
        "matrix_manifest_sha256": sha256_file(manifest_path),
        "validation_nll": result["validation"]["loss"],
        "test_nll": result["test"]["loss"],
        "test_perplexity": result["test"]["perplexity"],
        "payload_bytes": payload["total_bytes"],
        "quantization_seconds": result["quantization_seconds"],
    }


def main():
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "diff", "--", "gptq.py", "quant.py", "llama.py"], text=True
    )
    if commit != PINNED_COMMIT or dirty:
        raise ValueError("Upstream source integrity check failed")
    corpora = {name: verify(name) for name in ("wikitext2", "pg19")}
    result = {
        "status": "passed" if all(value["status"] == "passed" for value in corpora.values()) else "failed",
        "source_commit": commit,
        "corpora": corpora,
        "verifier_sha256": sha256_file(__file__),
        "scope": "Independent source/token/payload arithmetic/FP16 identity/result checks; packed roundtrip assertions and hashes were recorded during execution, not replayed from a saved checkpoint",
    }
    write_json(ROOT / "results/verification/gptq_external.json", result)
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
