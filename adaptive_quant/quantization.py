"""Grouped affine RTN with a real packed storage format.

Inference is a *reference fake-quantization backend*: packed weights are unpacked
into ordinary floating-point ``nn.Linear`` weights. ``model_bytes`` describes the
stored tensor payload, not runtime RAM/VRAM or torch.save container overhead. No
inference speedup or runtime memory saving is claimed by this implementation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import torch
from torch import Tensor, nn


SUPPORTED_BITS = (3, 4, 5)
BACKEND = "reference_fake_quant_dequantized_linear"
FORMAT = "adaptive_quant.packed_rtn.v1"


def _check_bits(bits: int) -> None:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {bits!r}")


def _check_group_size(group_size: int) -> None:
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")


def pack_bits(values: Tensor, bits: int) -> Tensor:
    """Pack unsigned codes, little-endian within bytes, into a CPU uint8 vector.

    Eight input codes produce exactly ``bits`` bytes. Final unused high bits are
    zero; no padding codes are included in the output byte count.
    """
    _check_bits(bits)
    values = torch.as_tensor(values).detach().cpu().reshape(-1)
    if values.is_floating_point() or values.is_complex() or values.dtype == torch.bool:
        raise ValueError("codes must have an integer dtype")
    if values.numel() and (values.min().item() < 0 or values.max().item() >= (1 << bits)):
        raise ValueError(f"codes must be in [0, {(1 << bits) - 1}]")
    count = values.numel()
    if count == 0:
        return torch.empty(0, dtype=torch.uint8)
    padded = torch.zeros(((count + 7) // 8) * 8, dtype=torch.uint8)
    padded[:count] = values.to(torch.uint8)
    blocks = padded.reshape(-1, 8)
    result = torch.zeros((blocks.shape[0], bits), dtype=torch.uint8)
    for index in range(8):
        byte, shift = divmod(index * bits, 8)
        result[:, byte] |= blocks[:, index] << shift
        if shift + bits > 8:
            result[:, byte + 1] |= blocks[:, index] >> (8 - shift)
    return result.flatten()[: (count * bits + 7) // 8].clone()


def unpack_bits(packed: Tensor, bits: int, count: int) -> Tensor:
    """Inverse of :func:`pack_bits`, returning ``count`` CPU uint8 codes."""
    _check_bits(bits)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    packed = torch.as_tensor(packed).detach().cpu()
    if packed.dtype != torch.uint8 or packed.ndim != 1:
        raise ValueError("packed must be a one-dimensional uint8 tensor")
    expected_bytes = (count * bits + 7) // 8
    if packed.numel() != expected_bytes:
        raise ValueError(f"expected {expected_bytes} packed bytes, got {packed.numel()}")
    if count == 0:
        return torch.empty(0, dtype=torch.uint8)
    blocks_count = (count + 7) // 8
    padded = torch.zeros(blocks_count * bits, dtype=torch.uint8)
    padded[:expected_bytes] = packed
    blocks = padded.reshape(-1, bits)
    result = torch.empty((blocks_count, 8), dtype=torch.uint8)
    for index in range(8):
        byte, shift = divmod(index * bits, 8)
        code = blocks[:, byte] >> shift
        if shift + bits > 8:
            code = code | (blocks[:, byte + 1] << (8 - shift))
        result[:, index] = code & ((1 << bits) - 1)
    return result.flatten()[:count].clone()


@dataclass(frozen=True)
class QuantizedTensor:
    """Packed affine tensor; scales are float32 and zero points are uint8.

    Groups run along the final dimension, restarting on every row. The last
    partial group has one scale and zero point, but stores only actual codes.
    """

    codes: Tensor
    scales: Tensor
    zeros: Tensor
    shape: tuple[int, ...]
    bits: int
    group_size: int

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scales, self.zeros))

    def dequantize(self, *, device=None, dtype: torch.dtype = torch.float32) -> Tensor:
        return dequantize_tensor(self, device=device, dtype=dtype)


def quantize_tensor(weight: Tensor, bits: int, group_size: int = 128) -> QuantizedTensor:
    """Round-to-nearest affine quantization, including zero in each group range.

    Float32 scales avoid FP16 scale overflow/underflow; their four bytes per group
    are explicitly included in ``nbytes`` and ``QuantizedModel.model_bytes``.
    Constant groups, including all-zero groups, are supported.
    """
    _check_bits(bits)
    _check_group_size(group_size)
    if not weight.is_floating_point() or weight.ndim < 1 or any(n == 0 for n in weight.shape):
        raise ValueError("weight must be a nonempty floating-point tensor")
    work = weight.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("weight must contain only finite float32-representable values")
    shape = tuple(weight.shape)
    width = shape[-1]
    groups_per_row = (width + group_size - 1) // group_size
    rows = work.reshape(-1, width)
    padded = torch.zeros((rows.shape[0], groups_per_row * group_size), dtype=torch.float32)
    padded[:, :width] = rows
    groups = padded.reshape(rows.shape[0], groups_per_row, group_size)
    minimum = groups.amin(dim=-1).clamp(max=0)
    maximum = groups.amax(dim=-1).clamp(min=0)
    qmax = (1 << bits) - 1
    # Divide before subtraction to avoid overflowing the finite float32 range.
    scales = maximum / qmax - minimum / qmax
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    zeros = torch.round(-minimum / scales).clamp(0, qmax).to(torch.uint8)
    codes = (torch.round(groups / scales.unsqueeze(-1)) + zeros.unsqueeze(-1)).clamp(0, qmax)
    codes = codes.to(torch.uint8).reshape(rows.shape[0], -1)[:, :width].contiguous()
    stat_shape = shape[:-1] + (groups_per_row,)
    return QuantizedTensor(
        codes=pack_bits(codes, bits),
        scales=scales.reshape(stat_shape).contiguous(),
        zeros=zeros.reshape(stat_shape).contiguous(),
        shape=shape,
        bits=bits,
        group_size=group_size,
    )


def dequantize_tensor(
    quantized: QuantizedTensor, *, device=None, dtype: torch.dtype = torch.float32
) -> Tensor:
    """Reconstruct floating-point weights from packed CPU storage."""
    _check_bits(quantized.bits)
    _check_group_size(quantized.group_size)
    shape = tuple(quantized.shape)
    if not shape or any(not isinstance(n, int) or n < 1 for n in shape):
        raise ValueError("quantized shape must contain positive integer dimensions")
    count = 1
    for size in shape:
        count *= size
    width = shape[-1]
    group_count = (width + quantized.group_size - 1) // quantized.group_size
    expected_stat_shape = shape[:-1] + (group_count,)
    if (
        tuple(quantized.scales.shape) != expected_stat_shape
        or tuple(quantized.zeros.shape) != expected_stat_shape
    ):
        raise ValueError("scale/zero-point shapes do not match tensor groups")
    if quantized.scales.dtype != torch.float32 or quantized.zeros.dtype != torch.uint8:
        raise ValueError("format requires float32 scales and uint8 zero points")
    scales = quantized.scales.detach().cpu().reshape(-1, group_count)
    zeros = quantized.zeros.detach().cpu().reshape(-1, group_count)
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("scales must be finite and positive")
    if (zeros > ((1 << quantized.bits) - 1)).any():
        raise ValueError("zero points exceed the code range")
    codes = unpack_bits(quantized.codes, quantized.bits, count).reshape(-1, width).float()
    group_indices = torch.arange(width) // quantized.group_size
    result = (codes - zeros[:, group_indices].float()) * scales[:, group_indices]
    return result.reshape(shape).to(device=device, dtype=dtype)


def quantizable_linear_names(model: nn.Module) -> tuple[str, ...]:
    """Return linear module names, excluding ``lm_head`` output projections."""
    return tuple(
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.split(".")[-1] != "lm_head"
    )


def _weight_key(name: str) -> str:
    return f"{name}.weight" if name else "weight"


def _tensor_key(tensor: Tensor) -> tuple:
    # state_dict makes distinct Tensor objects for tied parameters. Preserve and
    # count exact aliases once, using storage identity plus view geometry.
    return (
        str(tensor.device),
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


class QuantizedModel:
    """Manage reversible bit assignments derived from immutable CPU originals.

    ``config`` accepts 3/4/5 for grouped RTN and 16 for original, unquantized
    weights. For the latter, the original dtype is retained and charged at its
    actual byte size (float32 inputs are *not* falsely counted as FP16).
    ``set_config`` accepts partial updates. Tied selected weights are rejected
    because assigning independent bit widths to the same parameter is ambiguous.
    """

    backend = BACKEND

    def __init__(self, model: nn.Module, group_size: int = 128, matrix_names: Sequence[str] | None = None):
        _check_group_size(group_size)
        self.model = model
        self.group_size = group_size
        eligible = quantizable_linear_names(model)
        self.names = tuple(eligible if matrix_names is None else matrix_names)
        if len(set(self.names)) != len(self.names):
            raise ValueError("matrix_names contains duplicates")
        unknown = set(self.names) - set(eligible)
        if unknown:
            raise ValueError(f"not eligible linear matrix names: {sorted(unknown)}")
        modules = dict(model.named_modules())
        self._modules = {name: modules[name] for name in self.names}
        all_parameters = list(model.named_parameters(remove_duplicate=False))
        for name, module in self._modules.items():
            aliases = [
                key
                for key, parameter in all_parameters
                if _tensor_key(parameter) == _tensor_key(module.weight)
            ]
            if aliases != [_weight_key(name)]:
                raise ValueError(f"selected weight {name!r} is tied to {aliases}; exclude it")
        self.originals = {
            name: module.weight.detach().cpu().contiguous().clone() for name, module in self._modules.items()
        }
        self.config = dict.fromkeys(self.names, 16)
        self._quantized_keys = {_weight_key(name) for name in self.names}
        self._temporary_snapshots: list[dict[str, Tensor]] = []

    def _resolve_config(self, config: Mapping[str, int] | None) -> dict[str, int]:
        resolved = self.config.copy()
        if config is not None:
            unknown = set(config) - set(self.names)
            if unknown:
                raise ValueError(f"unknown matrix names: {sorted(unknown)}")
            for name, bits in config.items():
                if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (*SUPPORTED_BITS, 16):
                    raise ValueError(f"invalid bit width {bits!r} for {name}")
                resolved[name] = bits
        return resolved

    def set_config(self, config: Mapping[str, int]) -> None:
        """Apply partial updates, always quantizing original full-precision weights."""
        resolved = self._resolve_config(config)
        with torch.no_grad():
            for name in self.names:
                bits = resolved[name]
                if bits == self.config[name]:
                    continue
                original = self.originals[name]
                weight = (
                    original if bits == 16 else quantize_tensor(original, bits, self.group_size).dequantize()
                )
                target = self._modules[name].weight
                for snapshots in self._temporary_snapshots:
                    if name not in snapshots:
                        # Force an independent CPU allocation even for CPU models.
                        # Keep no extra GPU weight tensor alive during evaluation.
                        snapshots[name] = target.detach().to(device="cpu", copy=True)
                target.copy_(weight.to(device=target.device, dtype=target.dtype))
                self.config[name] = bits

    @contextmanager
    def temporary_config(self, config: Mapping[str, int]) -> Iterator["QuantizedModel"]:
        """Apply an assignment and restore exact previous weights without RTN.

        Only matrices changed through ``set_config`` during this scope receive
        independent CPU snapshots. Nested scopes and a partially failed update
        restore their respective entry states, retaining parameter identity.
        """
        previous = self.config.copy()
        snapshots: dict[str, Tensor] = {}
        self._temporary_snapshots.append(snapshots)
        try:
            self.set_config(config)
            yield self
        finally:
            self._temporary_snapshots.pop()
            with torch.no_grad():
                for name, weight in snapshots.items():
                    # copy_ handles CPU-to-device transfer without retaining a
                    # dequantized GPU copy, and preserves dtype/device/storage.
                    self._modules[name].weight.copy_(weight)
            self.config.update(previous)

    def _fixed_state(self) -> dict[str, Tensor]:
        return {
            key: value for key, value in self.model.state_dict().items() if key not in self._quantized_keys
        }

    def model_bytes(self, config: Mapping[str, int] | None = None) -> int:
        """Exact tensor payload estimate: codes + FP32 scales + uint8 zeros + fixed state.

        Includes biases, embeddings, excluded ``lm_head``, other parameters and
        persistent buffers; exact tied fixed tensors are counted only once.
        Python metadata and serialization-container overhead are excluded.
        """
        resolved = self._resolve_config(config)
        total = 0
        seen = set()
        for tensor in self._fixed_state().values():
            key = _tensor_key(tensor)
            if key not in seen:
                total += tensor.numel() * tensor.element_size()
                seen.add(key)
        for name, original in self.originals.items():
            bits = resolved[name]
            if bits == 16:
                total += original.numel() * original.element_size()
            else:
                groups_per_row = (original.shape[-1] + self.group_size - 1) // self.group_size
                groups = (original.numel() // original.shape[-1]) * groups_per_row
                total += (original.numel() * bits + 7) // 8 + groups * (4 + 1)
        return total

    def export(self, path: str | Path, config: Mapping[str, int] | None = None) -> Path:
        """Save packed tensors and fixed model state; architecture/tokenizer are external.

        The stored weights reconstruct inference without original FP weights.
        Changing bit widths requires the source FP checkpoint.
        """
        resolved = self._resolve_config(config)
        matrices = {}
        for name, original in self.originals.items():
            bits = resolved[name]
            if bits == 16:
                matrices[name] = {"bits": 16, "weight": original}
            else:
                quantized = quantize_tensor(original, bits, self.group_size)
                matrices[name] = {
                    "bits": bits,
                    "shape": quantized.shape,
                    "codes": quantized.codes,
                    "scales": quantized.scales,
                    "zeros": quantized.zeros,
                }
        # Clone to compact storage and preserve exact ties to match model_bytes.
        memo = {}
        fixed_state = {}
        for key, tensor in self._fixed_state().items():
            storage_key = _tensor_key(tensor)
            if storage_key not in memo:
                memo[storage_key] = tensor.detach().cpu().contiguous().clone()
            fixed_state[key] = memo[storage_key]
        payload = {
            "format": FORMAT,
            "backend": BACKEND,
            "group_size": self.group_size,
            "config": resolved,
            "matrices": matrices,
            "fixed_state": fixed_state,
            "tensor_payload_bytes": self.model_bytes(resolved),
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, destination)
        return destination


def apply_export(model: nn.Module, path: str | Path) -> dict[str, int]:
    """Load a packed export into a compatible architecture and return its config.

    Uses torch's restricted ``weights_only`` loader and validates all names and
    shapes before mutating the model. Inference remains floating-point reference
    inference; this function does not install a packed GPU kernel.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError("unsupported packed checkpoint format")
    group_size = payload["group_size"]
    _check_group_size(group_size)
    config = payload["config"]
    matrices = payload["matrices"]
    if set(config) != set(matrices):
        raise ValueError("checkpoint config and matrix names differ")
    eligible = set(quantizable_linear_names(model))
    if not set(matrices).issubset(eligible):
        raise ValueError("checkpoint matrices do not match eligible model linears")
    state = dict(payload["fixed_state"])
    for name, matrix in matrices.items():
        bits = matrix["bits"]
        if bits != config[name]:
            raise ValueError("checkpoint matrix and config bit widths differ")
        if bits == 16:
            value = matrix["weight"]
        else:
            value = QuantizedTensor(
                codes=matrix["codes"],
                scales=matrix["scales"],
                zeros=matrix["zeros"],
                shape=tuple(matrix["shape"]),
                bits=bits,
                group_size=group_size,
            ).dequantize()
        key = _weight_key(name)
        if key in state:
            raise ValueError(f"duplicate matrix in fixed state: {name}")
        state[key] = value
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError("checkpoint parameter/buffer names do not match the model")
    for name, value in state.items():
        if not isinstance(value, Tensor) or tuple(value.shape) != tuple(expected[name].shape):
            raise ValueError(f"checkpoint shape mismatch for {name}")
    model.load_state_dict(state, strict=True)
    return dict(config)


# Readable alias for callers that prefer load terminology.
load_export = apply_export
