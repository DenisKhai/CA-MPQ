#!/usr/bin/env python3
"""Persist the preregistered adaptive_ca / beta=1 model after completed test.

Exports only selected packed matrices, W8 endpoints and unchanged FP16 norms.
``load_export(model, directory, device='cuda:0')`` restores the complete model
without the temporary candidate bank or original weight files. The supplied
model must have the original architecture and FP16 parameter dtype.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from safetensors import safe_open

from adaptive_quant.artifacts import file_sha256 as sha
from adaptive_quant.evaluation import tensor_hash
from adaptive_quant.gptq_bank import unpack_candidate
from adaptive_quant.endpoint_quantization import ENDPOINTS, Int8EndpointBank, unpack_int8_endpoint

FORMAT = "adaptive_quant.export.v1"
ARCHITECTURE_FIELDS = (
    "model_type",
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "rms_norm_eps",
    "rope_theta",
    "rope_scaling",
    "max_position_embeddings",
    "tie_word_embeddings",
    "attention_bias",
    "mlp_bias",
    "pretraining_tp",
    "sliding_window",
)


def nbytes(value):
    return value.numel() * value.element_size()


def read_json(path):
    return json.loads(Path(path).read_text())


def safe_path(directory, relative):
    directory = Path(directory).resolve()
    path = (directory / relative).resolve()
    if directory not in path.parents:
        raise ValueError("Payload path escapes the export/source directory")
    return path


def verified_payload(path, entry, kind, device="cpu"):
    if sha(path) != entry["file_sha256"] or Path(path).stat().st_size != entry["serialized_bytes"]:
        raise ValueError("Packed file integrity mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload["shape"] != entry["shape"]
        or payload["bits"] != entry["bits"]
        or payload["group_size"] != entry["group_size"]
    ):
        raise ValueError("Packed representation metadata mismatch")
    if sum(nbytes(payload[key]) for key in ("codes", "scales", "zeros")) != entry["payload_bytes"]:
        raise ValueError("Packed payload byte count mismatch")
    for key, prefix in (("codes", "codes"), ("scales", "scales"), ("zeros", "zero_points")):
        if tensor_hash(payload[key]) != entry[prefix + "_sha256"]:
            raise ValueError("Packed buffer hash mismatch")
    if kind == "body":
        value = unpack_candidate(payload, device=device)
        expected = entry["fp16_sha256"]
    elif kind == "endpoint":
        value = unpack_int8_endpoint(payload, device=device)
        expected = entry["dequantized_fp16_sha256"]
    else:
        raise ValueError("Unknown payload kind")
    if tensor_hash(value) != expected:
        raise ValueError("Reconstructed FP16 tensor hash mismatch")
    return value


def read_fixed_norms(model_dir, records):
    """Read only the small unchanged tensors, with no full model allocation."""
    model_dir = Path(model_dir)
    index = read_json(model_dir / "model.safetensors.index.json")["weight_map"]
    values = {}
    for name, entry in records.items():
        with safe_open(safe_path(model_dir, index[name]), framework="pt", device="cpu") as source:
            value = source.get_tensor(name).to(torch.float16)
        if list(value.shape) != entry["shape"] or str(value.dtype) != entry["dtype"]:
            raise ValueError("Original fixed tensor shape/dtype mismatch")
        if tensor_hash(value) != entry["sha256"] or nbytes(value) != entry["bytes"]:
            raise ValueError("Original fixed tensor hash/size mismatch")
        values[name] = value
    return values


def _write_bundle(target, bank_dir, bank, selection, endpoint_dir, endpoints, fixed_values, provenance):
    """Write and CPU-reconstruct every selected payload before completing it."""
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    staging = target.with_name("." + target.name + ".building")
    staging.mkdir(parents=True, exist_ok=False)
    (staging / "matrices").mkdir()
    (staging / "endpoints").mkdir()
    entries = {}
    for index, name in enumerate(bank["names"]):
        bit = selection["config"][name]
        entry = copy.deepcopy(bank["matrices"][name][str(bit)])
        original = safe_path(bank_dir, entry["file"])
        relative = f"matrices/{index:03d}_w{bit}.pt"
        destination = staging / relative
        shutil.copyfile(original, destination)
        verified_payload(destination, entry, "body")
        entry["source_file"] = entry["file"]
        entry["file"] = relative
        entries[name] = entry
    endpoint_entries = {}
    for index, name in enumerate(ENDPOINTS):
        entry = copy.deepcopy(endpoints["endpoints"][name])
        destination = staging / "endpoints" / f"endpoint_{index}_w8.pt"
        shutil.copyfile(safe_path(endpoint_dir, entry["file"]), destination)
        verified_payload(destination, entry, "endpoint")
        entry["source_file"] = entry["file"]
        entry["file"] = str(destination.relative_to(staging))
        endpoint_entries[name] = entry
    fixed_path = staging / "fixed_fp16.pt"
    torch.save(fixed_values, fixed_path)
    restored_fixed = torch.load(fixed_path, map_location="cpu", weights_only=True)
    fixed_records = {name: bank["fixed_manifest"][name] for name in fixed_values}
    if set(restored_fixed) != set(fixed_records) or any(
        tensor_hash(restored_fixed[name]) != entry["sha256"] for name, entry in fixed_records.items()
    ):
        raise ValueError("Saved fixed tensor roundtrip mismatch")
    fixed_bytes = sum(nbytes(value) for value in restored_fixed.values())
    total = (
        sum(entry["payload_bytes"] for entry in entries.values())
        + sum(entry["payload_bytes"] for entry in endpoint_entries.values())
        + fixed_bytes
    )
    if total != selection["payload_bytes"] or total > selection["budget_bytes"]:
        raise ValueError("Exported actual payload does not match the frozen selection/budget")
    metadata = {
        "format": FORMAT,
        "status": "completed",
        "method": "adaptive_ca",
        "budget_ratio": 1.0,
        "names": list(bank["names"]),
        "config": selection["config"],
        "group_size": bank["group_size"],
        "matrices": entries,
        "endpoints": endpoint_entries,
        "fixed": {
            "file": fixed_path.name,
            "file_sha256": sha(fixed_path),
            "serialized_bytes": fixed_path.stat().st_size,
            "payload_bytes": fixed_bytes,
            "tensors": fixed_records,
        },
        "payload_bytes": total,
        "budget_bytes": selection["budget_bytes"],
        "serialized_tensor_files_bytes": sum(p.stat().st_size for p in staging.rglob("*.pt")),
        "all_exported_tensors_cpu_reconstructed_and_hash_verified": True,
        "native_inference_checkpoint": False,
        "semantics": "Self-contained packed selected weights; FP16 dequantized inference with original architecture, no bank or original weight files required",
        "provenance": provenance,
        "exporter_sha256": sha(__file__),
    }
    if "architecture" in provenance:
        (staging / "config.json").write_text(json.dumps(provenance["architecture"], indent=2) + "\n")
        metadata["architecture_config_sha256"] = sha(staging / "config.json")
    (staging / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    staging.rename(target)
    return metadata


def export_selected(dataset, *, bank_dir=None, result_dir=None, model_dir=None):
    result_dir = Path(result_dir or ROOT / "results/ca_mpq_v2" / dataset)
    bank_dir = Path(bank_dir or Path("/dev/shm/ca-mpq-v2") / dataset / "bank")
    model_dir = Path(model_dir or ROOT / "models/llama2-7b")
    freeze_path, test_path = result_dir / "frozen_selection.json", result_dir / "test_results.json"
    frozen, tested = read_json(freeze_path), read_json(test_path)
    if frozen["status"] != "frozen_before_test" or tested["status"] != "completed":
        raise ValueError("Export requires a frozen selection and completed held-out test")
    if (
        frozen["dataset"] != dataset
        or tested["dataset"] != dataset
        or tested["frozen_selection_sha256"] != sha(freeze_path)
    ):
        raise ValueError("Frozen/test identity mismatch")
    bank = read_json(bank_dir / "manifest.json")
    if bank["status"] != "completed" or sha(bank_dir / "manifest.json") != frozen["bank_manifest_sha256"]:
        raise ValueError("Frozen bank identity mismatch")
    matches = [
        row for row in frozen["selections"] if row["method"] == "adaptive_ca" and row["budget_ratio"] == 1.0
    ]
    if len(matches) != 1:
        raise ValueError("Expected exactly one preregistered adaptive_ca beta=1 selection")
    selected = matches[0]
    if (
        len(bank["names"]) != 224
        or set(selected["config"]) != set(bank["names"])
        or any(type(bit) is not int or bit not in (3, 4, 5) for bit in selected["config"].values())
    ):
        raise ValueError("Expected the complete Llama 2 7B selected matrix assignment")
    if (
        selected["endpoints_bits"] != 8
        or sha(safe_path(ROOT, selected["selection_file"])) != selected["selection_sha256"]
    ):
        raise ValueError("Frozen selection file/endpoint mismatch")
    identity = "8:" + "".join(str(selected["config"][name]) for name in bank["names"])
    tested_rows = [
        row for row in tested["rows"] if row["method"] == "adaptive_ca" and row["budget_ratio"] == 1.0
    ]
    if (
        len(tested_rows) != 1
        or tested_rows[0]["config_sha256"] != hashlib.sha256(identity.encode()).hexdigest()
        or tested_rows[0]["payload_bytes"] != selected["payload_bytes"]
    ):
        raise ValueError("Completed test does not identify this exact selected payload")
    endpoint_dir = result_dir / "endpoints"
    endpoints = read_json(endpoint_dir / "manifest.json")
    lightweight = SimpleNamespace(
        metadata=bank,
        names=bank["names"],
        bits=bank["bit_options"],
        model_bytes=lambda config: bank["fixed_weight_bytes"]
        + sum(bank["matrices"][name][str(bit)]["payload_bytes"] for name, bit in config.items()),
    )
    overlay_meta = Int8EndpointBank(lightweight, endpoints).metadata
    if (
        hashlib.sha256(json.dumps(overlay_meta, sort_keys=True).encode()).hexdigest()
        != frozen["endpoint_metadata_sha256"]
    ):
        raise ValueError("Frozen W8 endpoint identity mismatch")
    fixed_records = {name: entry for name, entry in bank["fixed_manifest"].items() if name not in ENDPOINTS}
    fixed_values = read_fixed_norms(model_dir, fixed_records)
    provenance = {
        "dataset": dataset,
        "frozen_selection_sha256": sha(freeze_path),
        "test_results_sha256": sha(test_path),
        "selection_sha256": selected["selection_sha256"],
        "bank_manifest_sha256": frozen["bank_manifest_sha256"],
        "endpoint_manifest_sha256": sha(endpoint_dir / "manifest.json"),
        "source_hashes": frozen["source_hashes"],
        "data_manifest_sha256": frozen["data_manifest_sha256"],
        "model": frozen["model"],
        "gptq_source": bank["source"],
        "gptq_parameters": bank["parameters"],
        "validation": selected["validation"],
        "test": tested_rows[0]["test"],
        "architecture": read_json(model_dir / "config.json"),
    }
    return _write_bundle(
        result_dir / "export", bank_dir, bank, selected, endpoint_dir, endpoints, fixed_values, provenance
    )


@torch.no_grad()
def load_export(model, directory, device="cuda:0"):
    """Restore all FP16 weights from the durable selected packed representation."""
    directory = Path(directory)
    meta = read_json(directory / "manifest.json")
    if meta.get("format") != FORMAT or meta.get("status") != "completed":
        raise ValueError("Unsupported or incomplete model export")
    if "architecture_config_sha256" in meta:
        if sha(directory / "config.json") != meta["architecture_config_sha256"]:
            raise ValueError("Exported architecture config integrity mismatch")
        architecture = read_json(directory / "config.json")
        if architecture != meta["provenance"]["architecture"] or not hasattr(model, "config"):
            raise ValueError("Exported architecture provenance/model config mismatch")
        for field in ARCHITECTURE_FIELDS:
            if field in architecture and getattr(model.config, field, None) != architecture[field]:
                raise ValueError(f"Model architecture config differs: {field}")
        attention = meta["provenance"].get("model", {}).get("attention_implementation")
        if attention is not None and getattr(model.config, "_attn_implementation", None) != attention:
            raise ValueError("Model attention implementation differs from the verified export")
    expected_names = (
        {name + ".weight" for name in meta["names"]} | set(meta["endpoints"]) | set(meta["fixed"]["tensors"])
    )
    parameters = dict(model.named_parameters())
    if set(parameters) != expected_names or any(
        value.dtype != torch.float16 for value in parameters.values()
    ):
        raise ValueError("Model architecture/FP16 parameter names do not match the export")
    if set(meta["names"]) != set(meta["matrices"]) or set(meta["config"]) != set(meta["names"]):
        raise ValueError("Export matrix assignment is incomplete")
    entries = [(name + ".weight", entry, "body") for name, entry in meta["matrices"].items()]
    entries += [(name, entry, "endpoint") for name, entry in meta["endpoints"].items()]
    for name, entry, kind in entries:
        if list(parameters[name].shape) != entry["shape"]:
            raise ValueError("Exported tensor shape mismatch")
        if kind == "body" and entry["bits"] != meta["config"][name[:-7]]:
            raise ValueError("Exported tensor bit assignment mismatch")
        path = safe_path(directory, entry["file"])
        if sha(path) != entry["file_sha256"] or path.stat().st_size != entry["serialized_bytes"]:
            raise ValueError("Exported file integrity mismatch")
    fixed_path = safe_path(directory, meta["fixed"]["file"])
    if (
        sha(fixed_path) != meta["fixed"]["file_sha256"]
        or fixed_path.stat().st_size != meta["fixed"]["serialized_bytes"]
    ):
        raise ValueError("Exported fixed file integrity mismatch")
    fixed = torch.load(fixed_path, map_location="cpu", weights_only=True)
    if set(fixed) != set(meta["fixed"]["tensors"]) or any(
        tensor_hash(fixed[name]) != entry["sha256"]
        or str(fixed[name].dtype) != entry["dtype"]
        or list(fixed[name].shape) != list(parameters[name].shape)
        for name, entry in meta["fixed"]["tensors"].items()
    ):
        raise ValueError("Exported fixed tensor integrity mismatch")
    fixed_size = sum(nbytes(value) for value in fixed.values())
    total = sum(entry["payload_bytes"] for _, entry, _ in entries) + fixed_size
    if (
        total != meta["payload_bytes"]
        or fixed_size != meta["fixed"]["payload_bytes"]
        or total > meta["budget_bytes"]
    ):
        raise ValueError("Exported payload accounting mismatch")
    model.to(device).eval()
    parameters = dict(model.named_parameters())
    for name, entry, kind in entries:
        parameters[name].data = verified_payload(safe_path(directory, entry["file"]), entry, kind, device)
    for name, value in fixed.items():
        parameters[name].data = value.to(device)
    model.ca_mpq_export_metadata = meta
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("wikitext2", "pg19"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    meta = export_selected(args.dataset)
    print(
        json.dumps(
            {
                key: meta[key]
                for key in (
                    "status",
                    "method",
                    "budget_ratio",
                    "payload_bytes",
                    "serialized_tensor_files_bytes",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
