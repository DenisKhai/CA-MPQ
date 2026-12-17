"""Frozen W3/W4/W5 GPTQ candidates anchored to a true-sequential W4 pass.

Every candidate for a matrix uses the same original FP16 weight and raw Hessian
collected in the W4 context. Only W4 is propagated to subsequent projections and
blocks. Mixed configurations select immutable candidates; they do not claim to
recompute true-sequential GPTQ statistics after every bit assignment.

Packed files contain actual codes, FP32 scales and uint8 zero points. The format
is a standardized representation, not an upstream native inference checkpoint.
Loading materializes every candidate on one device; selection then changes only
the Parameter's data pointer. Do not modify model weights in-place while a bank
is attached, because they share storage with immutable bank candidates.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Mapping

import torch

from .artifacts import file_sha256 as _file_hash, write_json as _write_json
from .evaluation import tensor_hash
from .quantization import quantizable_linear_names

FORMAT = "adaptive_quant.gptq_frozen_bank.v1"
PACKED_FORMAT = "adaptive_quant.gptq_packed_candidate.v1"
UPSTREAM_COMMIT = "2d65066eeb06a5c9ff5184d8cebdf33662c67faf"
ROOT = Path(__file__).resolve().parents[1]
SEQUENTIAL_GROUPS = (
    ("self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"),
    ("self_attn.o_proj",),
    ("mlp.up_proj", "mlp.gate_proj"),
    ("mlp.down_proj",),
)


@contextmanager
def calibration_hooks(modules, collectors):
    """Route each projection to its own GPTQ accumulator for a calibration pass."""
    handles = []
    try:
        for name, collector in collectors.items():

            def collect(module, inputs, outputs, target=collector):
                target.add_batch(inputs[0].detach(), outputs.detach())

            handles.append(modules[name].register_forward_hook(collect))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def _validate_bits(bits):
    bits = tuple(bits)
    if not bits or len(set(bits)) != len(bits) or 4 not in bits:
        raise ValueError("Unique bit options must include the W4 anchor")
    if any(isinstance(b, bool) or not isinstance(b, int) or b not in (3, 4, 5) for b in bits):
        raise ValueError("Only 3, 4 and 5 bit candidates are supported")
    return tuple(sorted(bits))


def _load_upstream():
    directory = ROOT / "vendor/gptq"
    commit = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError("Unexpected official GPTQ checkout revision")
    if subprocess.check_output(
        ["git", "-C", str(directory), "diff", "--", "gptq.py", "quant.py", "llama.py"]
    ):
        raise ValueError("Official GPTQ source files must remain unchanged")
    modules = {}
    old_quant = sys.modules.get("quant")
    try:
        for name in ("quant", "gptq"):
            spec = importlib.util.spec_from_file_location(
                f"_adaptive_quant_official_{name}", directory / f"{name}.py"
            )
            module = importlib.util.module_from_spec(spec)
            if name == "gptq":
                sys.modules["quant"] = modules["quant"]
            spec.loader.exec_module(module)
            modules[name] = module
    finally:
        if old_quant is None:
            sys.modules.pop("quant", None)
        else:
            sys.modules["quant"] = old_quant
    return (
        modules["gptq"].GPTQ,
        modules["quant"].Quantizer,
        {
            "repository": "https://github.com/IST-DASLab/gptq",
            "commit": commit,
            "paper": "https://arxiv.org/abs/2210.17323",
            "algorithm_modified": False,
            "source_hashes": {
                name: _file_hash(directory / name) for name in ("gptq.py", "quant.py", "llama.py")
            },
            "adapter_sha256": _file_hash(__file__),
            "five_bit_note": "The generic author Quantizer/fasterquant API supports maxq=31; W5 is not an upstream CLI option or native kernel claim",
        },
    )


def _pack_codes(codes, bits):
    """Little-endian packed codes, on the input device, without padding bytes."""
    codes = codes.flatten()
    count = codes.numel()
    padded = torch.zeros(((count + 7) // 8) * 8, dtype=torch.uint8, device=codes.device)
    padded[:count] = codes
    blocks = padded.reshape(-1, 8)
    packed = torch.zeros((blocks.shape[0], bits), dtype=torch.uint8, device=codes.device)
    for index in range(8):
        byte, shift = divmod(index * bits, 8)
        packed[:, byte] |= blocks[:, index] << shift
        if shift + bits > 8:
            packed[:, byte + 1] |= blocks[:, index] >> (8 - shift)
    return packed.flatten()[: (count * bits + 7) // 8].contiguous()


def _unpack_codes(packed, bits, count, device):
    if packed.dtype != torch.uint8 or packed.ndim != 1 or packed.numel() != (count * bits + 7) // 8:
        raise ValueError("Invalid packed code buffer")
    padded = torch.zeros(((count + 7) // 8) * bits, dtype=torch.uint8, device=device)
    padded[: packed.numel()] = packed.to(device)
    blocks = padded.reshape(-1, bits)
    codes = torch.empty((blocks.shape[0], 8), dtype=torch.uint8, device=device)
    for index in range(8):
        byte, shift = divmod(index * bits, 8)
        value = blocks[:, byte] >> shift
        if shift + bits > 8:
            value = value | (blocks[:, byte + 1] << (8 - shift))
        codes[:, index] = value & ((1 << bits) - 1)
    return codes.flatten()[:count]


def unpack_candidate(payload, *, device="cpu", dtype=torch.float16):
    """Reconstruct one saved GPTQ candidate without original model weights."""
    if payload.get("format") != PACKED_FORMAT or payload.get("bits") not in (3, 4, 5):
        raise ValueError("Unsupported packed GPTQ format")
    shape = tuple(payload["shape"])
    group_size = payload["group_size"]
    if len(shape) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in shape):
        raise ValueError("Expected a nonempty matrix shape")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("Invalid group size")
    expected_stats = (shape[0], (shape[1] + group_size - 1) // group_size)
    scales, zeros = payload["scales"], payload["zeros"]
    if tuple(scales.shape) != expected_stats or tuple(zeros.shape) != expected_stats:
        raise ValueError("Wrong scale/zero shape")
    if scales.dtype != torch.float32 or zeros.dtype != torch.uint8:
        raise ValueError("Expected FP32 scales and uint8 zero points")
    if not torch.isfinite(scales).all() or not (scales > 0).all() or (zeros >= (1 << payload["bits"])).any():
        raise ValueError("Invalid scale/zero values")
    codes = _unpack_codes(payload["codes"], payload["bits"], math.prod(shape), device).reshape(shape)
    groups = torch.arange(shape[1], device=device) // group_size
    scales, zeros = scales.to(device), zeros.to(device)
    return ((codes.float() - zeros[:, groups].float()) * scales[:, groups]).to(dtype)


@torch.no_grad()
def pack_candidate(weight, scales, zeros, bits, group_size):
    """Recover integer GPTQ codes and prove the packed FP16 roundtrip exactly.

    Scales and zero points must be the actual observed upstream static grids;
    this function never estimates new quantizer parameters from the weights.
    """
    if bits not in (3, 4, 5) or isinstance(bits, bool) or weight.ndim != 2:
        raise ValueError("Expected a matrix with 3, 4 or 5 bits")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("Invalid group size")
    expected = (weight.shape[0], (weight.shape[1] + group_size - 1) // group_size)
    if tuple(scales.shape) != expected or tuple(zeros.shape) != expected:
        raise ValueError("Static group metadata shape mismatch")
    scales = scales.to(device=weight.device, dtype=torch.float32)
    zeros = zeros.to(device=weight.device, dtype=torch.float32)
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("Scales must be finite and positive")
    if not torch.isfinite(zeros).all() or not torch.equal(zeros, zeros.round()):
        raise ValueError("Zero points must be finite integers")
    if zeros.min() < 0 or zeros.max() >= (1 << bits):
        raise ValueError("Zero point outside code range")
    group_indices = torch.arange(weight.shape[1], device=weight.device) // group_size
    codes = torch.round(weight.float() / scales[:, group_indices]) + zeros[:, group_indices]
    if not torch.isfinite(codes).all() or codes.min() < 0 or codes.max() >= (1 << bits):
        raise ValueError("Weight cannot be represented with the observed GPTQ grids")
    payload = {
        "format": PACKED_FORMAT,
        "shape": list(weight.shape),
        "bits": bits,
        "group_size": group_size,
        "codes": _pack_codes(codes.to(torch.uint8), bits).cpu(),
        "scales": scales.cpu().contiguous(),
        "zeros": zeros.to(torch.uint8).cpu().contiguous(),
    }
    restored = unpack_candidate(payload, device=weight.device, dtype=weight.dtype)
    if not torch.equal(restored, weight):
        raise ValueError("GPTQ packed candidate does not reproduce upstream weights exactly")
    details = {
        "bits": bits,
        "group_size": group_size,
        "shape": list(weight.shape),
        "dtype": str(weight.dtype),
        "codes_bytes": _nbytes(payload["codes"]),
        "scales_bytes": _nbytes(payload["scales"]),
        "zero_points_bytes": _nbytes(payload["zeros"]),
        "g_idx_bytes": 0,
        "payload_bytes": sum(_nbytes(payload[key]) for key in ("codes", "scales", "zeros")),
        "codes_sha256": tensor_hash(payload["codes"]),
        "scales_sha256": tensor_hash(payload["scales"]),
        "zero_points_sha256": tensor_hash(payload["zeros"]),
        "fp16_sha256": tensor_hash(weight),
        "exact_fp16_roundtrip": True,
    }
    return payload, details


def _fixed_manifest(model, names):
    selected = {name + ".weight" for name in names}
    records = {}
    seen = set()
    for name, value in model.state_dict().items():
        if name in selected:
            continue
        identity = (
            value.untyped_storage().data_ptr(),
            value.storage_offset(),
            tuple(value.shape),
            tuple(value.stride()),
        )
        if identity in seen:
            continue
        seen.add(identity)
        records[name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "bytes": _nbytes(value),
            "sha256": tensor_hash(value),
        }
    return records


class _CapturedInput(Exception):
    pass


def _first_block_inputs(model, calibration):
    records = []

    def capture(module, args, kwargs):
        records.append((args[0].detach(), kwargs.copy()))
        raise _CapturedInput

    handle = model.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        device = next(model.parameters()).device
        for row in calibration:
            try:
                model(input_ids=row[None, :-1].to(device), use_cache=False)
            except _CapturedInput:
                pass
    finally:
        handle.remove()
    if len(records) != len(calibration):
        raise RuntimeError("Not all calibration inputs were captured")
    return records


def _forward(layer, hidden, kwargs):
    result = layer(hidden, **kwargs)
    return result[0] if isinstance(result, tuple) else result


@torch.no_grad()
def build_bank(model, calibration_blocks, output_dir, bits=(3, 4, 5), group_size=128):
    """Create a complete packed bank; leave ``model`` in the W4 anchor state.

    The output directory must be empty. Calibration contains context+1 real
    tokens per row, exactly as in Evaluator; only ``blocks[:, :-1]`` is fed.
    This function is not thread-safe with other uses of the same upstream
    Quantizer class. It does not evaluate validation or test data.
    """
    bits = _validate_bits(bits)
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be positive")
    if calibration_blocks.ndim != 2 or min(calibration_blocks.shape) < 1 or calibration_blocks.shape[1] < 2:
        raise ValueError("Expected nonempty [samples, context+1] calibration")
    if calibration_blocks.dtype not in (torch.int32, torch.int64):
        raise ValueError("Calibration tokens must be integers")
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("The original GPTQ implementation requires CUDA")
    if any(value.dtype != torch.float16 for value in model.parameters()):
        raise ValueError("GPTQ calibration requires FP16 model parameters")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite a nonempty GPTQ bank directory")
    (output_dir / "matrices").mkdir()
    GPTQ, Quantizer, source = _load_upstream()
    names = tuple(
        f"model.layers.{i}.{name}"
        for i in range(len(model.model.layers))
        for group in SEQUENTIAL_GROUPS
        for name in group
    )
    if set(names) != set(quantizable_linear_names(model)):
        raise ValueError("Expected exactly the seven Llama projection matrices per block")
    fixed = _fixed_manifest(model, names)
    metadata = {
        "format": FORMAT,
        "status": "building",
        "source": source,
        "names": list(names),
        "bit_options": list(bits),
        "baseline_bits": 4,
        "group_size": group_size,
        "calibration_hash": tensor_hash(calibration_blocks),
        "calibration_shape": list(calibration_blocks.shape),
        "calibration_input_tokens": len(calibration_blocks) * (calibration_blocks.shape[1] - 1),
        "calibration_alignment": "input_ids=calibration_blocks[:, :-1]",
        "fixed_manifest": fixed,
        "fixed_weight_bytes": sum(item["bytes"] for item in fixed.values()),
        "parameters": {
            "perchannel": True,
            "symmetric": False,
            "mse": False,
            "damp_percent": 0.01,
            "block_size": 128,
            "act_order": True,
            "static_groups": True,
            "true_sequential_anchor": True,
            "anchor_bits": 4,
        },
        "candidate_semantics": "Each matrix uses identical original FP16 W and raw H for all bits; H comes from the sequential W4 anchor. Mixed selection does not recompute downstream GPTQ statistics.",
        "payload_semantics": "Actual packed codes + FP32 scales + uint8 zeros + fixed parameter bytes; no container overhead or native inference checkpoint claim",
        "matrices": {},
        "completed_blocks": 0,
        "completed_candidates": 0,
    }
    manifest_path = output_dir / "manifest.json"
    _write_json(manifest_path, metadata)
    original_find = Quantizer.find_params
    observed = []

    def observe(quantizer, x, weight=False):
        result = original_find(quantizer, x, weight=weight)
        if weight:
            observed.append(
                (
                    tuple(x.shape),
                    quantizer.scale.detach().flatten().clone(),
                    quantizer.zero.detach().flatten().clone(),
                )
            )
        return result

    Quantizer.find_params = observe
    algorithm_seconds = packing_seconds = 0.0
    model.eval()
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        records = _first_block_inputs(model, calibration_blocks)
        matrix_index = 0
        for block_index, layer in enumerate(model.model.layers):
            modules = dict(layer.named_modules())
            for group in SEQUENTIAL_GROUPS:
                collectors = {name: GPTQ(modules[name]) for name in group}
                with calibration_hooks(modules, collectors):
                    for hidden, kwargs in records:
                        _forward(layer, hidden, kwargs)
                for name in group:
                    module = modules[name]
                    original = module.weight.detach().clone()
                    raw_h = collectors[name].H
                    original_hash = tensor_hash(original)
                    hessian_hash = tensor_hash(raw_h)
                    full_name = f"model.layers.{block_index}.{name}"
                    metadata["matrices"][full_name] = {}
                    anchor = None
                    try:
                        for bit in bits:
                            module.weight.data = original
                            branch = GPTQ(module)
                            branch.H = raw_h.clone()
                            branch.nsamples = collectors[name].nsamples
                            branch.quantizer = Quantizer()
                            branch.quantizer.configure(bit, perchannel=True, sym=False, mse=False)
                            observed.clear()
                            torch.cuda.synchronize(device)
                            quant_start = time.perf_counter()
                            branch.fasterquant(
                                blocksize=128,
                                percdamp=0.01,
                                groupsize=group_size,
                                actorder=True,
                                static_groups=True,
                            )
                            torch.cuda.synchronize(device)
                            branch_seconds = time.perf_counter() - quant_start
                            algorithm_seconds += branch_seconds
                            expected_groups = (original.shape[1] + group_size - 1) // group_size
                            if len(observed) != expected_groups + 1 or observed[0][0] != tuple(
                                original.shape
                            ):
                                raise ValueError("Unexpected upstream static-grid calls")
                            grids = observed[1:]
                            for index, (shape, _, _) in enumerate(grids):
                                if shape != (
                                    original.shape[0],
                                    min(group_size, original.shape[1] - index * group_size),
                                ):
                                    raise ValueError("Static grid column groups do not match original order")
                            pack_start = time.perf_counter()
                            payload, entry = pack_candidate(
                                module.weight,
                                torch.stack([value[1] for value in grids], dim=1),
                                torch.stack([value[2] for value in grids], dim=1),
                                bit,
                                group_size,
                            )
                            relative = f"matrices/{matrix_index:03d}_w{bit}.pt"
                            file_path = output_dir / relative
                            torch.save(payload, file_path)
                            entry.update(
                                file=relative,
                                file_sha256=_file_hash(file_path),
                                serialized_bytes=file_path.stat().st_size,
                                original_weight_sha256=original_hash,
                                raw_hessian_sha256=hessian_hash,
                                calibration_sequences=collectors[name].nsamples,
                                fasterquant_seconds=branch_seconds,
                            )
                            metadata["matrices"][full_name][str(bit)] = entry
                            metadata["completed_candidates"] += 1
                            torch.cuda.synchronize(device)
                            packing_seconds += time.perf_counter() - pack_start
                            if bit == 4:
                                anchor = module.weight.detach()
                            del payload
                            branch.free()
                            del branch
                            observed.clear()
                    finally:
                        module.weight.data = anchor if anchor is not None else original
                    collectors[name].free()
                    del original, raw_h
                    matrix_index += 1
                del collectors
            records = [(_forward(layer, hidden, kwargs), kwargs) for hidden, kwargs in records]
            torch.cuda.synchronize(device)
            metadata.update(completed_blocks=block_index + 1, elapsed_seconds=time.perf_counter() - start)
            _write_json(manifest_path, metadata)
            print(
                f"GPTQ bank block {block_index + 1}/{len(model.model.layers)}, candidates {metadata['completed_candidates']}",
                flush=True,
            )
        if _fixed_manifest(model, names) != fixed:
            raise ValueError("GPTQ unexpectedly modified fixed parameters")
        torch.cuda.synchronize(device)
        metadata.update(
            status="completed",
            fixed_weights_unchanged=True,
            build_seconds=time.perf_counter() - start,
            fasterquant_seconds=algorithm_seconds,
            packing_verification_save_seconds=packing_seconds,
            all_candidates_exact_fp16_roundtrip=True,
            total_payload_by_uniform_bits={
                str(bit): metadata["fixed_weight_bytes"]
                + sum(matrix[str(bit)]["payload_bytes"] for matrix in metadata["matrices"].values())
                for bit in bits
            },
            total_serialized_candidate_bytes=sum(
                entry["serialized_bytes"]
                for matrix in metadata["matrices"].values()
                for entry in matrix.values()
            ),
        )
        _write_json(manifest_path, metadata)
        return metadata
    except Exception:
        metadata.update(
            status="failed", traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - start
        )
        _write_json(manifest_path, metadata)
        raise
    finally:
        Quantizer.find_params = original_find


class GPTQBank:
    """Immutable candidate tensors with constant-time weight-pointer selection."""

    def __init__(self, model, directory, device):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "manifest.json").read_text())
        meta = self.metadata
        if meta.get("format") != FORMAT or meta.get("status") != "completed":
            raise ValueError("The GPTQ bank is not a completed supported bank")
        self.names = tuple(meta["names"])
        if len(set(self.names)) != len(self.names) or set(self.names) != set(quantizable_linear_names(model)):
            raise ValueError("Model projection names do not match the bank")
        self.bits = _validate_bits(meta["bit_options"])
        self.group_size = meta["group_size"]
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        if _fixed_manifest(model, self.names) != meta["fixed_manifest"]:
            raise ValueError("Model fixed tensors differ from the GPTQ bank source")
        if meta["fixed_weight_bytes"] != sum(entry["bytes"] for entry in meta["fixed_manifest"].values()):
            raise ValueError("Incorrect fixed tensor byte total")
        modules = dict(model.named_modules())
        self._modules = {name: modules[name] for name in self.names}
        self._variants = {}
        self.config = dict.fromkeys(self.names, 4)
        for name in self.names:
            self._variants[name] = {}
            for bit in self.bits:
                entry = meta["matrices"][name][str(bit)]
                file_path = (self.directory / entry["file"]).resolve()
                if self.directory.resolve() not in file_path.parents:
                    raise ValueError("Candidate path escapes bank directory")
                if _file_hash(file_path) != entry["file_sha256"]:
                    raise ValueError(f"Candidate file hash mismatch: {name}/{bit}")
                payload = torch.load(file_path, map_location="cpu", weights_only=True)
                if payload["bits"] != bit or payload["group_size"] != self.group_size:
                    raise ValueError("Candidate bit/group metadata mismatch")
                if (
                    list(self._modules[name].weight.shape) != payload["shape"]
                    or payload["shape"] != entry["shape"]
                ):
                    raise ValueError("Candidate matrix shape mismatch")
                measured_bytes = sum(_nbytes(payload[key]) for key in ("codes", "scales", "zeros"))
                if measured_bytes != entry["payload_bytes"] or entry["exact_fp16_roundtrip"] is not True:
                    raise ValueError("Candidate byte count or roundtrip assertion invalid")
                weight = unpack_candidate(payload, device=self.device, dtype=self._modules[name].weight.dtype)
                if tensor_hash(weight) != entry["fp16_sha256"]:
                    raise ValueError("Decoded GPTQ candidate hash mismatch")
                self._variants[name][bit] = weight
                if bit == 4:
                    self._modules[name].weight.data = weight
        self.loaded_candidate_count = sum(len(value) for value in self._variants.values())
        self.resident_candidate_bytes = sum(
            _nbytes(value) for options in self._variants.values() for value in options.values()
        )
        for bit in self.bits:
            if (
                self.model_bytes(dict.fromkeys(self.names, bit))
                != meta["total_payload_by_uniform_bits"][str(bit)]
            ):
                raise ValueError("Uniform bank payload total mismatch")

    def _resolved(self, updates):
        resolved = self.config.copy()
        if updates is not None:
            unknown = set(updates) - set(self.names)
            if unknown:
                raise ValueError(f"Unknown matrix names: {sorted(unknown)}")
            for name, bit in updates.items():
                if isinstance(bit, bool) or not isinstance(bit, int) or bit not in self.bits:
                    raise ValueError(f"Invalid bit width for {name}: {bit}")
                resolved[name] = bit
        return resolved

    @torch.no_grad()
    def set_config(self, updates: Mapping[str, int]):
        resolved = self._resolved(updates)
        for name in self.names:
            if resolved[name] != self.config[name]:
                self._modules[name].weight.data = self._variants[name][resolved[name]]
        self.config = resolved

    @contextmanager
    def temporary_config(self, updates):
        previous = self.config.copy()
        try:
            self.set_config(updates)
            yield self
        finally:
            self.set_config(previous)

    def model_bytes(self, updates=None):
        resolved = self._resolved(updates)
        return self.metadata["fixed_weight_bytes"] + sum(
            self.metadata["matrices"][name][str(bit)]["payload_bytes"] for name, bit in resolved.items()
        )


def load_bank(model, directory, device="cuda:0"):
    """Load every immutable candidate and attach the uniform W4 configuration."""
    return GPTQBank(model, directory, device)
