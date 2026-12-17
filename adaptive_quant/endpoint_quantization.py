"""Explicit W8 embedding/head overlay for an already verified GPTQ bank.

Evaluate the original W4/FP16-endpoint baseline before calling this module.
The source bank metadata and body candidates remain unchanged. The shared model
then uses W8 endpoints; callers must use the returned wrapper for byte accounting.
Saved payloads are reusable across search/test processes with identical sources.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path

import torch

from .artifacts import file_sha256 as _file_hash, write_json as _write_json
from .evaluation import tensor_hash

FORMAT = "adaptive_quant.int8_endpoints.v1"
ENDPOINTS = ("model.embed_tokens.weight", "lm_head.weight")
GROUP_SIZE = 128


def _nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def _metadata_hash(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def unpack_int8_endpoint(payload, *, device="cpu", dtype=torch.float16):
    if payload.get("format") != FORMAT or payload.get("bits") != 8:
        raise ValueError("Unsupported endpoint representation")
    rows, columns = payload["shape"]
    group_size = payload["group_size"]
    if min(rows, columns, group_size) < 1:
        raise ValueError("Invalid endpoint dimensions")
    groups = (columns + group_size - 1) // group_size
    codes, scales, zeros = (payload[key] for key in ("codes", "scales", "zeros"))
    if codes.dtype != torch.uint8 or codes.ndim != 1 or codes.numel() != rows * columns:
        raise ValueError("Invalid endpoint byte buffer")
    if scales.dtype != torch.float32 or zeros.dtype != torch.uint8:
        raise ValueError("Endpoint scales/zero points require FP32/uint8")
    if tuple(scales.shape) != (rows, groups) or tuple(zeros.shape) != (rows, groups):
        raise ValueError("Invalid endpoint group shape")
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("Endpoint scales must be finite and positive")
    indices = torch.arange(columns, device=device) // group_size
    codes = codes.to(device).reshape(rows, columns)
    scales, zeros = scales.to(device), zeros.to(device)
    return ((codes.float() - zeros[:, indices].float()) * scales[:, indices]).to(dtype)


@torch.no_grad()
def quantize_int8_endpoint(weight, group_size=GROUP_SIZE):
    """Affine grouped RTN, with actual uint8 storage and exact reconstruction."""
    if weight.ndim != 2 or weight.dtype != torch.float16:
        raise ValueError("Expected an FP16 endpoint matrix")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    rows, columns = weight.shape
    work = weight.detach().float()
    if not torch.isfinite(work).all():
        raise ValueError("Endpoint weights must be finite")
    groups = (columns + group_size - 1) // group_size
    if columns % group_size:
        padded = torch.zeros((rows, groups * group_size), dtype=torch.float32, device=weight.device)
        padded[:, :columns] = work
        grouped = padded.reshape(rows, groups, group_size)
    else:
        grouped = work.reshape(rows, groups, group_size)
    minimum = grouped.amin(dim=-1).clamp(max=0)
    maximum = grouped.amax(dim=-1).clamp(min=0)
    scales = maximum / 255 - minimum / 255
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    zeros = torch.round(-minimum / scales).clamp(0, 255).to(torch.uint8)
    codes = (torch.round(grouped / scales[:, :, None]) + zeros[:, :, None]).clamp(0, 255).to(torch.uint8)
    codes = codes.reshape(rows, -1)[:, :columns].contiguous()
    indices = torch.arange(columns, device=weight.device) // group_size
    reference = ((codes.float() - zeros[:, indices].float()) * scales[:, indices]).to(weight.dtype)
    payload = {
        "format": FORMAT,
        "bits": 8,
        "group_size": group_size,
        "shape": [rows, columns],
        "codes": codes.flatten().cpu().contiguous(),
        "scales": scales.cpu().contiguous(),
        "zeros": zeros.cpu().contiguous(),
    }
    restored = unpack_int8_endpoint(payload, device=weight.device, dtype=weight.dtype)
    if not torch.equal(reference, restored):
        raise ValueError("W8 endpoint packed roundtrip failed")
    difference = reference.float() - work
    details = {
        "shape": [rows, columns],
        "bits": 8,
        "group_size": group_size,
        "original_bytes": _nbytes(weight),
        "original_fp16_sha256": tensor_hash(weight),
        "codes_bytes": _nbytes(payload["codes"]),
        "scales_bytes": _nbytes(payload["scales"]),
        "zero_points_bytes": _nbytes(payload["zeros"]),
        "payload_bytes": sum(_nbytes(payload[key]) for key in ("codes", "scales", "zeros")),
        "codes_sha256": tensor_hash(payload["codes"]),
        "scales_sha256": tensor_hash(payload["scales"]),
        "zero_points_sha256": tensor_hash(payload["zeros"]),
        "dequantized_fp16_sha256": tensor_hash(reference),
        "exact_fp16_roundtrip": True,
        "roundtrip_meaning": "Packed bytes reconstruct the quantized FP16 weights exactly, not the original FP16 weights",
        "weight_max_absolute_error": difference.abs().max().item(),
        "weight_relative_l2_error": (difference.norm() / work.norm().clamp(min=1e-30)).item(),
    }
    return payload, restored, details


class Int8EndpointBank:
    def __init__(self, bank, manifest):
        self._base = bank
        self.endpoint_manifest = copy.deepcopy(manifest)
        # Preserve source metadata verbatim as source evidence; the explicit
        # overlay and accounting fields describe the new effective model.
        self.metadata = copy.deepcopy(bank.metadata)
        self.metadata["endpoint_quantization"] = copy.deepcopy(manifest)
        self.metadata["effective_fixed_weight_bytes"] = (
            bank.metadata["fixed_weight_bytes"] - manifest["saved_bytes"]
        )
        self.metadata["effective_total_payload_by_uniform_bits"] = {
            str(bit): bank.model_bytes(dict.fromkeys(bank.names, bit)) - manifest["saved_bytes"]
            for bit in bank.bits
        }
        self.metadata["effective_payload_semantics"] = (
            "Source GPTQ-bank bytes minus original FP16 embedding/head bytes plus the saved actual W8 endpoint payload; source fixed_manifest is preserved for provenance only"
        )

    def __getattr__(self, name):
        return getattr(self._base, name)

    def set_config(self, updates):
        self._base.set_config(updates)

    @contextmanager
    def temporary_config(self, updates):
        with self._base.temporary_config(updates):
            yield self

    def model_bytes(self, updates=None):
        return self._base.model_bytes(updates) - self.endpoint_manifest["saved_bytes"]


@torch.no_grad()
def apply_int8_endpoints(bank, output_dir):
    """Apply/reload W8/G128 endpoints to a previously loaded, verified bank.

    The saved endpoint manifest is stable on reuse so that search cache and
    pre-test configuration hashes do not change between processes.
    """
    if "endpoint_quantization" in bank.metadata:
        raise ValueError("W8 endpoints have already been applied")
    parameters = dict(bank.model.named_parameters())
    source_records = bank.metadata["fixed_manifest"]
    current_hashes = {}
    for name in ENDPOINTS:
        if name not in parameters or name not in source_records:
            raise ValueError(f"Missing original fixed endpoint: {name}")
        if parameters[name].dtype != torch.float16:
            raise ValueError("Original endpoints must be FP16")
        current_hashes[name] = tensor_hash(parameters[name])
        if current_hashes[name] != source_records[name]["sha256"]:
            raise ValueError("Apply the overlay only after loading the original verified bank")
    if parameters[ENDPOINTS[0]].data_ptr() == parameters[ENDPOINTS[1]].data_ptr():
        raise ValueError("Tied embedding/head storage is not supported by this overlay")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    base_identity = _metadata_hash(bank.metadata)
    restored_weights = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format") != FORMAT or manifest.get("status") != "completed":
            raise ValueError("Endpoint directory is not a completed supported overlay")
        if manifest["base_bank_metadata_sha256"] != base_identity or manifest["source"][
            "adapter_sha256"
        ] != _file_hash(__file__):
            raise ValueError("Endpoint overlay belongs to a different source bank or implementation")
        for name in ENDPOINTS:
            entry = manifest["endpoints"][name]
            if entry["original_fp16_sha256"] != current_hashes[name]:
                raise ValueError("Original endpoint hash mismatch")
            path = (output_dir / entry["file"]).resolve()
            if output_dir.resolve() not in path.parents or _file_hash(path) != entry["file_sha256"]:
                raise ValueError("Endpoint payload path/hash mismatch")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload["group_size"] != GROUP_SIZE or payload["shape"] != list(parameters[name].shape):
                raise ValueError("Endpoint representation shape/group mismatch")
            if sum(_nbytes(payload[key]) for key in ("codes", "scales", "zeros")) != entry["payload_bytes"]:
                raise ValueError("Endpoint payload byte count mismatch")
            restored = unpack_int8_endpoint(
                payload, device=parameters[name].device, dtype=parameters[name].dtype
            )
            if tensor_hash(restored) != entry["dequantized_fp16_sha256"]:
                raise ValueError("Restored endpoint weight hash mismatch")
            restored_weights[name] = restored
    else:
        if any(output_dir.iterdir()):
            raise FileExistsError("Refusing to overwrite an incomplete endpoint directory")
        entries = {}
        for index, name in enumerate(ENDPOINTS):
            payload, restored, entry = quantize_int8_endpoint(parameters[name], GROUP_SIZE)
            path = output_dir / f"endpoint_{index}_w8.pt"
            torch.save(payload, path)
            entry.update(file=path.name, file_sha256=_file_hash(path), serialized_bytes=path.stat().st_size)
            entries[name] = entry
            restored_weights[name] = restored
        original_bytes = sum(entry["original_bytes"] for entry in entries.values())
        packed_bytes = sum(entry["payload_bytes"] for entry in entries.values())
        manifest = {
            "format": FORMAT,
            "status": "completed",
            "bits": 8,
            "group_size": GROUP_SIZE,
            "base_bank_metadata_sha256": base_identity,
            "source": {
                "algorithm": "Grouped asymmetric RTN including zero in each range",
                "adapter_sha256": _file_hash(__file__),
            },
            "endpoints": entries,
            "original_endpoint_bytes": original_bytes,
            "packed_endpoint_bytes": packed_bytes,
            "saved_bytes": original_bytes - packed_bytes,
            "all_exact_fp16_roundtrip": True,
            "native_inference_kernel": False,
            "semantics": "Explicit endpoint overlay; body bank candidates and W4-context Hessians are unchanged",
        }
        _write_json(manifest_path, manifest)
    actual_original = sum(_nbytes(parameters[name]) for name in ENDPOINTS)
    actual_packed = sum(entry["payload_bytes"] for entry in manifest["endpoints"].values())
    if (
        actual_original != manifest["original_endpoint_bytes"]
        or actual_packed != manifest["packed_endpoint_bytes"]
    ):
        raise ValueError("Endpoint aggregate byte count mismatch")
    if actual_original - actual_packed != manifest["saved_bytes"]:
        raise ValueError("Endpoint byte savings mismatch")
    for name, value in restored_weights.items():
        parameters[name].data = value
    return Int8EndpointBank(bank, manifest)
