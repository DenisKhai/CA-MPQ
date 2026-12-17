#!/usr/bin/env python3
"""Evaluate GGUF weights with the exact HF token blocks and evaluation backend.

This measures quality after dequantization, not native GGUF speed or runtime
memory. Every HF parameter is replaced; the first FP16 GGUF must reconstruct
all original HF weights exactly after casting to the HF parameter dtype.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor/llama.cpp/gguf-py"))
import gguf

from adaptive_quant.artifacts import file_sha256 as file_hash
from adaptive_quant.data import _load_prepared
from adaptive_quant.artifacts import write_json as _write_json
from adaptive_quant.evaluation import Evaluator, tensor_hash
from adaptive_quant.models import load_model
from adaptive_quant.quantization import apply_export

SPLITS = ("calibration", "validation", "test")


def reverse_qk_permutation(weights: np.ndarray, heads: int) -> np.ndarray:
    """Inverse llama.cpp permutation, as transformers.LlamaTensorProcessor.

    Q uses num_attention_heads and K uses num_key_value_heads, including GQA.
    """
    if heads < 1 or weights.shape[0] % (2 * heads):
        raise ValueError("Invalid Q/K tensor dimensions for the attention head count")
    return (
        weights.reshape(heads, weights.shape[0] // heads // 2, 2, *weights.shape[1:])
        .swapaxes(2, 1)
        .reshape(weights.shape)
    )


def _field(reader, key):
    field = reader.get_field(key)
    return field.contents() if field is not None else None


def _matches_hf_shape(shape, expected) -> bool:
    """Allow only extra leading singleton NumPy axes from GGML padding."""
    shape, expected = tuple(int(n) for n in shape), tuple(expected)
    padding = len(shape) - len(expected)
    return padding >= 0 and all(n == 1 for n in shape[:padding]) and shape[padding:] == expected


def validate_tensor_mapping(model, reader, *, require_fp16: bool = False) -> dict:
    """Preflight exact coverage, metadata, shapes and dequantizer support."""
    if getattr(model.config, "model_type", None) != "llama":
        raise ValueError("The GGUF bridge supports the Llama architecture only")
    expected_metadata = {
        "general.architecture": "llama",
        "llama.block_count": model.config.num_hidden_layers,
        "llama.embedding_length": model.config.hidden_size,
        "llama.attention.head_count": model.config.num_attention_heads,
        "llama.attention.head_count_kv": model.config.num_key_value_heads,
    }
    for key, expected in expected_metadata.items():
        if _field(reader, key) != expected:
            raise ValueError(
                f"GGUF architecture metadata mismatch: {key}: {_field(reader, key)!r} != {expected!r}"
            )
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if len({parameter.data_ptr() for parameter in parameters.values()}) != len(parameters):
        raise ValueError("Tied HF parameters are unsupported by the strict Llama 2 bridge")
    if set(model.state_dict()) != set(parameters):
        raise ValueError(
            "Unexpected persistent HF buffers; their GGUF mapping must be implemented explicitly"
        )
    name_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, model.config.num_hidden_layers)
    mapping = {}
    for name in parameters:
        gguf_name = name_map.get_name(name, try_suffixes=(".weight", ".bias"))
        if gguf_name is None or gguf_name in mapping:
            raise ValueError(f"Missing or nonunique GGUF mapping for HF parameter {name}")
        mapping[gguf_name] = name
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    if len(tensors) != len(reader.tensors):
        raise ValueError("Duplicate GGUF tensor names")
    missing, extra = set(mapping) - set(tensors), set(tensors) - set(mapping)
    if missing or extra:
        raise ValueError(f"GGUF tensor coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    floating_types = {gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32}
    supported = floating_types | set(gguf.quants._type_traits)
    for gguf_name, hf_name in mapping.items():
        tensor = tensors[gguf_name]
        if not _matches_hf_shape(tensor.shape[::-1], parameters[hf_name].shape):
            raise ValueError(f"GGUF shape mismatch for {gguf_name} -> {hf_name}")
        if tensor.tensor_type not in supported:
            raise ValueError(f"GGUF dequantizer does not support {tensor.tensor_type.name} for {gguf_name}")
        if require_fp16 and tensor.tensor_type not in floating_types:
            raise ValueError(
                f"FP16 identity reference contains quantized tensor {gguf_name}: {tensor.tensor_type.name}"
            )
    return mapping


@torch.no_grad()
def apply_gguf(model, path: str | Path, *, require_fp16_identity: bool = False) -> dict:
    """Stream one dequantized tensor at a time into existing HF parameters."""
    path = Path(path).resolve()
    digest = file_hash(path)
    reader = gguf.GGUFReader(path)
    mapping = validate_tensor_mapping(model, reader, require_fp16=require_fp16_identity)
    parameters = dict(model.named_parameters())
    types, type_bytes, tensor_records = Counter(), Counter(), []
    for tensor in reader.tensors:
        hf_name = mapping[tensor.name]
        parameter = parameters[hf_name]
        try:
            values = gguf.dequantize(tensor.data, tensor.tensor_type)
        except NotImplementedError as error:
            raise ValueError(
                f"Unsupported GGUF dequantization {tensor.tensor_type.name}: {tensor.name}"
            ) from error
        if not _matches_hf_shape(values.shape, parameter.shape):
            raise ValueError(f"Decoded GGUF shape mismatch: {tensor.name}")
        # llama-quantize may retain four GGML dimensions even for vectors and
        # matrices. Strip only validated singleton padding before Q/K rotation.
        values = values.reshape(tuple(parameter.shape))
        if ".attn_q." in tensor.name:
            values = reverse_qk_permutation(values, model.config.num_attention_heads)
        elif ".attn_k." in tensor.name:
            values = reverse_qk_permutation(values, model.config.num_key_value_heads)
        # torch.tensor makes an independent, writable CPU allocation even when
        # values is a read-only GGUF mmap. Never retain a second GPU model.
        restored = torch.tensor(values, dtype=parameter.dtype, device="cpu")
        if not bool(torch.isfinite(restored).all()):
            raise ValueError(f"Nonfinite GGUF weights after HF dtype conversion: {tensor.name}")
        if require_fp16_identity and not torch.equal(restored, parameter.detach().cpu()):
            raise ValueError(
                f"FP16 GGUF identity check failed for {tensor.name} -> {hf_name}; evaluation aborted"
            )
        parameter.copy_(restored)
        types[tensor.tensor_type.name] += 1
        type_bytes[tensor.tensor_type.name] += tensor.n_bytes
        tensor_records.append(
            {
                "gguf_name": tensor.name,
                "hf_name": hf_name,
                "type": tensor.tensor_type.name,
                "shape": list(parameter.shape),
                "payload_bytes": tensor.n_bytes,
            }
        )
    return {
        "model_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "tensor_payload_bytes": sum(tensor.n_bytes for tensor in reader.tensors),
        "sha256": digest,
        "tensor_types": dict(types),
        "tensor_type_bytes": dict(type_bytes),
        "parameter_count": sum(parameter.numel() for parameter in parameters.values()),
        "parameter_tensors": len(parameters),
        "strict_parameter_coverage": True,
        "fp16_identity_verified": require_fp16_identity,
        "tensor_mapping": tensor_records,
    }


def load_exact_data(directory: str | Path, tokenizer, config: dict) -> tuple[dict, dict, dict]:
    """Validate complete prepared splits without resampling or retokenization."""
    directory = Path(directory).resolve()
    manifest_path = directory / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    settings = {"name": manifest["dataset"], "seq_len": manifest["seq_len"], "prepared_dir": str(directory)}
    # Reuse the pipeline's tokenizer, provenance, tensor/text hash and split
    # disjointness checks. No samples/offsets are passed: every original block
    # is retained. The validation copy is deleted immediately.
    with tempfile.TemporaryDirectory(prefix="ca-mpq-gguf-data-") as temporary:
        data = _load_prepared({}, settings, tokenizer, Path(temporary))
    data = {split: data[split] for split in SPLITS}
    for split, blocks in data.items():
        if tensor_hash(blocks) != manifest["splits"][split]["tensor_sha256"]:
            raise ValueError(f"Exact HF input hash mismatch: {split}")
    requested = config.get("dataset", {})
    if requested.get("seq_len", manifest["seq_len"]) != manifest["seq_len"]:
        raise ValueError("Config and saved HF data have different context lengths")
    evidence = {
        "data_dir": str(directory),
        "data_manifest_sha256": file_hash(manifest_path),
        "input_hashes": {split: tensor_hash(blocks) for split, blocks in data.items()},
        "tensor_file_sha256": {split: file_hash(directory / f"{split}.pt") for split in SPLITS},
    }
    return data, manifest, evidence


def parse_variants(values: list[str]) -> list[tuple[str, Path]]:
    variants = []
    for value in values:
        label, separator, path = value.partition("=")
        if not separator or not label or not path:
            raise ValueError("Each --gguf must be LABEL=PATH")
        variants.append((label, Path(path).resolve()))
    if not variants or variants[0][0] != "FP16":
        raise ValueError("The first --gguf must be FP16=PATH for mandatory identity verification")
    if len({label for label, _ in variants}) != len(variants):
        raise ValueError("GGUF variant labels must be unique")
    if len({path for _, path in variants}) != len(variants):
        raise ValueError("Each GGUF variant must have a distinct file")
    for _, path in variants:
        if not path.is_file():
            raise FileNotFoundError(path)
    return variants


def verify_packed_exports(
    model,
    evaluator,
    data: dict,
    reference: dict,
    *,
    reference_dir: Path,
    tolerance: float = 1e-6,
    verification: dict | None = None,
) -> dict:
    """Restore recorded packed exports and reproduce their saved HF losses.

    ``apply_export`` checks complete state coverage and tensor shapes before
    loading with strict=True, so no weight from the preceding GGUF survives.
    The existing model and exact validation/test tensors are reused.
    """
    result = verification if verification is not None else {}
    result.update(status="running", absolute_nll_tolerance=tolerance, exports=[])
    try:
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Packed-export NLL tolerance must be finite and nonnegative")
        searches = [search for search in reference.get("searches", []) if search.get("export_path")]
        if not searches:
            raise ValueError("Packed-export verification requested but the reference run records no exports")
        for search in searches:
            recorded_path = Path(search["export_path"])
            candidates = (
                [recorded_path]
                if recorded_path.is_absolute()
                else [recorded_path, ROOT / recorded_path, reference_dir / recorded_path]
            )
            path = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
            if path is None:
                raise FileNotFoundError(f"Recorded packed export is missing: {recorded_path}")
            row = {
                "status": "running",
                "path": str(path),
                "sha256": file_hash(path),
                "serialized_bytes": path.stat().st_size,
                "method": search.get("method"),
                "budget_ratio": search.get("budget_ratio"),
                "loss_differences": {},
            }
            result["exports"].append(row)
            # Inspect metadata through mmap, without loading a second packed
            # checkpoint into RAM alongside apply_export's reconstruction.
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            row.update(
                tensor_payload_bytes=payload.get("tensor_payload_bytes"),
                packed_format=payload.get("format"),
                group_size=payload.get("group_size"),
            )
            del payload
            print(f"Verifying packed export in existing HF model: {path}", flush=True)
            restored_config = apply_export(model, path)
            row["reference_config_matches"] = restored_config == search["config"]
            if not row["reference_config_matches"]:
                raise ValueError(f"Packed export config differs from reference search: {path}")
            row["strict_state_coverage"] = True
            row["config"] = restored_config
            if row["tensor_payload_bytes"] != search["size_bytes"]:
                raise ValueError(f"Packed export payload size differs from reference search: {path}")
            expected_losses = {
                "validation": float(search["validation_loss"]),
                "test": float(search["test"]["loss"]),
            }
            for split in ("validation", "test"):
                metrics = evaluator.evaluate(data[split]).to_dict()
                row[split] = metrics
                difference = metrics["loss"] - expected_losses[split]
                row["loss_differences"][split] = difference
                expected_tokens = data[split].shape[0] * (data[split].shape[1] - 1)
                if metrics["tokens"] != expected_tokens:
                    raise ValueError(f"Packed export evaluated an incorrect number of {split} tokens")
                if split == "test" and metrics["tokens"] != search["test"]["tokens"]:
                    raise ValueError("Packed export test token count differs from reference search")
                if (
                    not math.isfinite(metrics["loss"])
                    or not math.isfinite(expected_losses[split])
                    or abs(difference) > tolerance
                ):
                    raise ValueError(
                        f"Packed export {split} NLL differs by {difference:.9g}, "
                        f"exceeding tolerance {tolerance:.9g}: {path}"
                    )
            row["status"] = "completed"
        result["status"] = "completed"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        if result["exports"] and result["exports"][-1]["status"] == "running":
            result["exports"][-1]["status"] = "failed"
        raise
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", required=True, type=Path)
    result.add_argument("--data-dir", required=True, type=Path)
    result.add_argument("--gguf", required=True, action="append", metavar="LABEL=PATH")
    result.add_argument("--output", required=True, type=Path)
    result.add_argument("--budget-bytes", type=int)
    result.add_argument(
        "--device", help="Override only the HF device, e.g. cuda:0 within CUDA_VISIBLE_DEVICES"
    )
    result.add_argument(
        "--verify-packed-exports",
        action="store_true",
        help="Restore reference packed exports in the loaded model and verify validation/test NLL",
    )
    return result


def run(args) -> dict:
    variants = parse_variants(args.gguf)
    if args.budget_bytes is not None and args.budget_bytes <= 0:
        raise ValueError("--budget-bytes must be positive")
    config = json.loads(args.config.read_text())
    original_device = config.get("model", {}).get("device", "auto")
    if args.device is not None:
        config.setdefault("model", {})["device"] = args.device
    data_directory = args.data_dir.resolve()
    reference_path = data_directory.parent / "results.json"
    status_path = data_directory.parent / "run_status.json"
    if (
        not reference_path.is_file()
        or not status_path.is_file()
        or json.loads(status_path.read_text()).get("status") != "completed"
    ):
        raise ValueError(
            "--data-dir must belong to a completed Python experiment with results.json and run_status.json"
        )
    reference = json.loads(reference_path.read_text())
    if config.get("batch_size", 1) != reference["config"].get("batch_size", 1):
        raise ValueError("GGUF bridge must use the same evaluation batch size as the Python experiment")
    torch.set_num_threads(int(config.get("threads", 4)))
    torch.manual_seed(int(config.get("seed", 42)))
    result = {
        "schema_version": 1,
        "status": "running",
        "backend": "gguf_dequantized_hf_linear",
        "variants": {},
        "config": config,
        "device_override": args.device,
        "original_config_device": original_device,
        "config_path": str(args.config.resolve()),
        "config_sha256": file_hash(args.config),
        "reference_results": str(reference_path),
        "reference_results_sha256": file_hash(reference_path),
        "decoder_sources": {
            name: file_hash(ROOT / "vendor/llama.cpp/gguf-py/gguf" / name)
            for name in ("quants.py", "tensor_mapping.py", "gguf_reader.py")
        },
        "budget_bytes": args.budget_bytes,
        "protocol": {
            "target_alignment": "logits(input_ids[:, :-1]) -> input_ids[:, 1:]",
            "batch_size": int(config.get("batch_size", 1)),
            "performance_note": "Dequantized HF teacher-forced inference; not native GGUF speed or memory",
            "size_note": "GGUF file bytes include metadata; tensor_payload_bytes excludes metadata/alignment",
            "fp16_verification": "torch.equal for every mapped original HF parameter after target dtype cast",
        },
    }
    _write_json(args.output, result)
    started = time.perf_counter()
    try:
        model, tokenizer, metadata = load_model(config)
        data, manifest, evidence = load_exact_data(data_directory, tokenizer, config)
        if manifest != reference["dataset_manifest"]:
            raise ValueError("Saved data manifest differs from the completed Python experiment")
        if (
            reference["model"]["source_revision"] != metadata["source_revision"]
            or reference["model"]["dtype"] != metadata["dtype"]
            or reference["model"].get("attention_implementation") != metadata.get("attention_implementation")
        ):
            raise ValueError(
                "GGUF bridge must use the same HF revision, dtype and attention backend as the Python experiment"
            )
        result.update(model=metadata, dataset_manifest=manifest, **evidence)
        evaluator = Evaluator(model, batch_size=result["protocol"]["batch_size"])
        for index, (label, path) in enumerate(variants):
            print(f"Loading GGUF into HF: {label}: {path}", flush=True)
            row = apply_gguf(model, path, require_fp16_identity=index == 0)
            if args.budget_bytes is not None:
                row["within_budget"] = row["file_size_bytes"] <= args.budget_bytes
            # Calibration is the warmup and a recorded quality measurement.
            for split in SPLITS:
                row[split] = evaluator.evaluate(data[split]).to_dict()
                print(
                    f"{label} {split}: NLL={row[split]['loss']:.9f} PPL={row[split]['perplexity']:.9f}",
                    flush=True,
                )
            result["variants"][label] = row
            _write_json(args.output, result)
        if args.verify_packed_exports:
            result["packed_export_verification"] = {}
            verify_packed_exports(
                model,
                evaluator,
                data,
                reference,
                reference_dir=reference_path.parent,
                verification=result["packed_export_verification"],
            )
            _write_json(args.output, result)
        result.update(
            status="completed",
            wall_seconds=time.perf_counter() - started,
            total_sweeps=evaluator.sweeps,
            forward_batches=evaluator.forward_batches,
        )
    except Exception as error:
        result.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            wall_seconds=time.perf_counter() - started,
        )
        _write_json(args.output, result)
        raise
    _write_json(args.output, result)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except Exception as error:
        # Also record failures before run() reaches model loading, such as a
        # missing FP16 file or an incomplete reference experiment.
        existing = json.loads(args.output.read_text()) if args.output.is_file() else {}
        if existing.get("status") != "failed":
            _write_json(
                args.output,
                {"schema_version": 1, "status": "failed", "error": f"{type(error).__name__}: {error}"},
            )
        raise


if __name__ == "__main__":
    main()
