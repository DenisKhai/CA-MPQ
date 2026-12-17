#!/usr/bin/env python3
"""Audit both completed AWQ measurements and their native payload ledgers."""

import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptive_quant.artifacts import file_sha256 as sha
from adaptive_quant.artifacts import write_json as _write_json
from adaptive_quant.evaluation import tensor_hash
from metrics import matches_source


def audit(dataset):
    directory = ROOT / "results/external_baselines/awq" / dataset
    result_path, payload_path = directory / "results.json", directory / "payload.json"
    result, payload = [json.loads(path.read_text()) for path in (result_path, payload_path)]
    assert result["status"] == "completed"
    assert result["source"]["commit"] == "d6e797a42b9ef7778de8ee2352116e0f48a78d61"
    assert matches_source(ROOT, "scripts/awq_baseline.py", result["source"]["runner_sha256"])
    for path, digest in result["source"]["files"].items():
        assert sha(ROOT / "vendor/awq_official" / path) == digest, path
    assert result["parameters"]["calibration_input_tokens"] == 512
    assert result["parameters"]["context_length"] == 128
    assert result["parameters"]["group_size"] == 128
    assert result["parameters"]["bits"] == 4
    for split, expected_shape in (("calibration", (4, 129)), ("validation", (4, 129)), ("test", (16, 129))):
        path = ROOT / f"results/llama2_7b_{dataset}/data/{split}.pt"
        values = torch.load(path, weights_only=True)
        assert tuple(values.shape) == expected_shape
        assert sha(path) == result["data"]["tensor_file_sha256"][split]
        assert tensor_hash(values) == result["token_hashes"][split]
        if split == "calibration":
            assert tensor_hash(values[:, :-1]) == result["calibration_input_sha256"]
        else:
            metric = result[split]
            assert metric["tokens"] == (512 if split == "validation" else 2048)
            assert math.isfinite(metric["loss"])
            assert math.isclose(math.exp(metric["loss"]), metric["perplexity"], rel_tol=1e-14)
    assert result["fp16_verification"]["status"] == "passed"
    assert all(abs(delta) < 1e-6 for delta in result["fp16_verification"]["nll_differences"].values())
    names = {
        f"model.layers.{layer}.{suffix}"
        for layer in range(32)
        for suffix in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    }
    assert len(payload["matrices"]) == 224
    assert {row["name"] for row in payload["matrices"]} == names
    for row in payload["matrices"]:
        assert row["integer_roundtrip_exact"] is True
        assert {tensor["name"] for tensor in row["buffers"]} == {"qweight", "scales", "scaled_zeros"}
        rows, columns = row["shape"]
        padded_groups = math.ceil((columns // 128) / 8) * 8
        expected = {
            "qweight": ([rows // 4, columns], "torch.int16"),
            "scales": ([padded_groups, rows], "torch.float16"),
            "scaled_zeros": ([padded_groups, rows], "torch.float16"),
        }
        for buffer in row["buffers"]:
            shape, dtype = expected[buffer["name"]]
            assert buffer["shape"] == shape and buffer["dtype"] == dtype
            assert buffer["bytes"] == math.prod(shape) * 2
            assert len(buffer["sha256"]) == 64
        assert row["bytes"] == sum(buffer["bytes"] for buffer in row["buffers"])
    assert len(payload["fixed_parameters"]) == 67
    assert all(
        row["bytes"] == math.prod(row["shape"]) * 2 and row["dtype"] == "torch.float16"
        for row in payload["fixed_parameters"]
    )
    actual = sum(row["bytes"] for row in payload["matrices"] + payload["fixed_parameters"])
    assert actual == payload["total_bytes"] == result["payload"]["total_bytes"] == 3966246912
    assert payload["fixed_bytes"] + payload["quantized_bytes"] == actual
    assert payload["serialized_file_bytes"] is None
    assert math.isclose(
        result["quantization_seconds"],
        result["timings"]["awq_search_seconds"]
        + result["timings"]["pseudo_quantization_seconds"]
        + result["timings"]["native_packing_seconds"],
        abs_tol=1e-9,
    )
    cache_path = directory / "awq_search.pt"
    assert sha(cache_path) == result["search"]["sha256"]
    cache = torch.load(cache_path, weights_only=True, map_location="cpu")
    assert len(cache["scale"]) == result["search"]["scale_entries"] == 128
    assert len(cache["clip"]) == result["search"]["clip_entries"] == 160
    for previous, followers, scale in cache["scale"]:
        assert previous.startswith("model.layers.") and followers
        assert all(name in names for name in followers)
        assert torch.isfinite(scale).all() and (scale > 0).all()
    for name, threshold in cache["clip"]:
        assert name in names
        assert torch.isfinite(threshold).all() and (threshold >= 0).all()
    return {
        "dataset": dataset,
        "status": "passed",
        "result_sha256": sha(result_path),
        "payload_sha256": sha(payload_path),
        "source_files_checked": len(result["source"]["files"]),
        "exact_input_splits_checked": 3,
        "native_integer_roundtrip_records_checked": 224,
        "native_buffer_shapes_bytes_checked": 672,
        "fixed_parameter_records_checked": 67,
        "native_payload_bytes": actual,
        "validation_nll": result["validation"]["loss"],
        "test_nll": result["test"]["loss"],
        "test_perplexity": result["test"]["perplexity"],
        "quantization_seconds": result["quantization_seconds"],
    }


def main():
    torch.set_num_threads(4)
    audit_result = {
        "status": "passed",
        "datasets": [audit(dataset) for dataset in ("wikitext2", "pg19")],
        "scope": "Independent consistency checks of completed metric JSON, native buffer ledgers, frozen input hashes, source hashes and saved AWQ search caches. Native integer roundtrips were performed during each measurement and are checked here as 224 recorded attestations per corpus; native CUDA inference was not executed.",
    }
    path = ROOT / "results/external_baselines/awq/awq_audit.json"
    _write_json(path, audit_result)
    print(json.dumps(audit_result, indent=2))


if __name__ == "__main__":
    main()
