#!/usr/bin/env python3
"""Run the pinned authors' AWQ search and packer, with common HF evaluation.

No installed package is changed. The optional CUDA extension is disabled because
only authors' Python search/packing and dequantized HF quality are measured.
Run with CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/awq_baseline.py.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = ROOT / "vendor/awq_official"
COMMIT = "d6e797a42b9ef7778de8ee2352116e0f48a78d61"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(AUTHOR))
sys.path.insert(0, str(ROOT / "scripts"))

from adaptive_quant.artifacts import file_sha256 as file_hash, write_json as _write_json
from adaptive_quant.evaluation import Evaluator, tensor_hash, resident_parameter_bytes
from adaptive_quant.models import load_model
from evaluate_gguf_hf import load_exact_data


def fail_cuda_kernel(name):
    def unavailable(*args, **kwargs):
        raise RuntimeError(f"Native AWQ kernel {name} is disabled in this HF quality experiment")

    return unavailable


def author_imports():
    # Upstream unconditionally imports the optional extension, including on its
    # documented pseudo-quantization path. This placeholder never runs kernels.
    extension = types.ModuleType("awq_inference_engine")
    extension.__getattr__ = lambda name: fail_cuda_kernel(name)
    extension.__file__ = "disabled-native-kernels"
    sys.modules["awq_inference_engine"] = extension
    from awq.quantize.pre_quant import run_awq
    from awq.quantize.quantizer import pseudo_quantize_tensor
    from awq.quantize.qmodule import WQLinear, pack_intweight

    return run_awq, pseudo_quantize_tensor, WQLinear, pack_intweight


def tensor_digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def unpack_native(packed: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    """Invert the published pack_intweight interleave=4,kstride=64 exactly."""
    values = packed.detach().cpu().numpy().astype(np.uint16)
    values = values.reshape(rows // 4, columns // 64, 64)
    unpacked = np.stack([(values >> (4 * shift)) & 15 for shift in range(4)], axis=-1)
    unpacked = unpacked.reshape(rows // 4, columns // 64, 4, 64)
    unpacked = unpacked.transpose(0, 2, 1, 3).reshape(rows, columns)
    unpacked = unpacked.reshape(rows, columns // 32, 4, 2, 4)
    unpacked = unpacked.transpose(0, 1, 2, 4, 3).reshape(rows, columns // 32, 32)
    unpacked = unpacked.reshape(rows, columns // 32, 4, 4, 2)
    unpacked = unpacked.transpose(0, 1, 3, 2, 4).reshape(rows, columns)
    return torch.from_numpy(unpacked.astype(np.int32).copy())


def packer_self_test(pack_intweight):
    generator = torch.Generator().manual_seed(9817)
    records = []
    for rows, columns in ((8, 128), (256, 4096), (64, 11008)):
        codes = torch.randint(0, 16, (rows, columns), generator=generator, dtype=torch.int32)
        packed = pack_intweight(codes, interleave=4, kstride=64)
        restored = unpack_native(packed, rows, columns)
        if not torch.equal(codes, restored):
            raise RuntimeError("Official native AWQ pack/unpack test failed")
        records.append(
            {"shape": [rows, columns], "exact": True, "packed_bytes": packed.numel() * packed.element_size()}
        )
    return records


@contextmanager
def exact_calibration_adapter(inputs):
    """Adapt data/API only, without modifying AWQ's mathematical operations."""
    import awq.utils.calib_data as calibration
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    original_loader, original_forward = calibration.get_calib_dataset, LlamaDecoderLayer.forward

    def prepared_loader(data, tokenizer, n_samples, block_size):
        if data != "frozen_calibration" or (n_samples, block_size) != tuple(inputs.shape):
            raise ValueError("AWQ requested unexpected calibration blocks")
        return [row.unsqueeze(0) for row in inputs]

    def tuple_forward(self, *args, **kwargs):
        result = original_forward(self, *args, **kwargs)
        return (result,) if isinstance(result, torch.Tensor) else result

    calibration.get_calib_dataset = prepared_loader
    LlamaDecoderLayer.forward = tuple_forward
    try:
        yield
    finally:
        calibration.get_calib_dataset = original_loader
        LlamaDecoderLayer.forward = original_forward


def evaluate_splits(evaluator, data):
    return {split: evaluator.evaluate(data[split]).to_dict() for split in ("validation", "test")}


@torch.no_grad()
def quantize_pack_restore(model, pseudo_quantize_tensor, WQLinear, output_dir):
    """Actually create native buffers and stream their dequantized values to HF.

    Native CUDA kernels use half FMA(q, scale, scaled_zero). Products of a 4-bit
    integer and an FP16 value are exact in FP32; compute the sum in FP32 and cast
    once to FP16. This includes the native FP16 rounding of scaled_zero, unlike
    the author's pseudo quantizer which evaluates (q - integer_zero) * scale.
    """
    layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name.startswith("model.layers.")
    ]
    if len(layers) != 224:
        raise ValueError(f"Expected 224 quantized Llama2 matrices, got {len(layers)}")
    quantized_names = {name + ".weight" for name, _ in layers}
    fixed = []
    for name, parameter in model.named_parameters():
        if name not in quantized_names:
            fixed.append(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "dtype": str(parameter.dtype),
                    "bytes": parameter.numel() * parameter.element_size(),
                    "sha256": tensor_digest(parameter),
                }
            )
    records = []
    total_quant_seconds = total_pack_seconds = total_bridge_seconds = 0.0
    for index, (name, module) in enumerate(layers):
        module.cuda()
        torch.cuda.synchronize()
        start = time.perf_counter()
        pseudo, scales, zeros = pseudo_quantize_tensor(
            module.weight.data, n_bit=4, zero_point=True, q_group_size=128, get_scale_zp=True
        )
        module.weight.copy_(pseudo)
        torch.cuda.synchronize()
        total_quant_seconds += time.perf_counter() - start
        # This is the exact official real_quantize_model_weight conversion.
        start = time.perf_counter()
        packed = WQLinear.from_linear(module, 4, 128, False, scales, zeros)
        torch.cuda.synchronize()
        total_pack_seconds += time.perf_counter() - start
        start = time.perf_counter()
        codes_cpu = unpack_native(packed.qweight, module.out_features, module.in_features)
        codes = codes_cpu.to(module.weight.device)
        group_codes = codes.reshape(module.out_features, -1, 128)
        # Independent check of every unpacked code against the operation used
        # by official WQLinear.from_linear; no truncation/clamping is hidden.
        expected = torch.round(
            (pseudo.reshape(module.out_features, -1, 128) + (zeros * scales).unsqueeze(-1))
            / scales.unsqueeze(-1)
        ).int()
        if not torch.equal(group_codes, expected):
            raise ValueError(f"Native AWQ integer pack/unpack mismatch: {name}")
        groups = module.in_features // 128
        restored = (
            (
                group_codes.float() * packed.scales[:groups].T.float().unsqueeze(-1)
                + packed.scaled_zeros[:groups].T.float().unsqueeze(-1)
            )
            .half()
            .reshape_as(pseudo)
        )
        if not torch.isfinite(restored).all():
            raise ValueError(f"Nonfinite native AWQ dequantization: {name}")
        max_pseudo_delta = float((restored.float() - pseudo.float()).abs().max())
        module.weight.copy_(restored)
        buffer_records = []
        for key, tensor in packed.state_dict().items():
            buffer_records.append(
                {
                    "name": key,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "bytes": tensor.numel() * tensor.element_size(),
                    "sha256": tensor_digest(tensor),
                }
            )
        records.append(
            {
                "name": name,
                "shape": list(module.weight.shape),
                "bytes": sum(row["bytes"] for row in buffer_records),
                "buffers": buffer_records,
                "integer_roundtrip_exact": True,
                "max_native_vs_pseudo_weight_difference": max_pseudo_delta,
                "dequantized_weight_sha256": tensor_digest(restored),
            }
        )
        module.cpu()
        del packed, pseudo, scales, zeros, codes, codes_cpu, group_codes, expected, restored
        torch.cuda.synchronize()
        total_bridge_seconds += time.perf_counter() - start
        if (index + 1) % 7 == 0:
            print(f"Native AWQ pack/restore: {index + 1}/224 matrices", flush=True)
    payload = {
        "format": "official AWQ WQLinear: interleaved int16 packed W4, FP16 scales and scaled_zeros",
        "description": "Actual allocated native buffer nbytes including group padding; fixed FP16 parameters included. No serialized checkpoint is retained; not a file-size measurement.",
        "total_bytes": sum(row["bytes"] for row in records + fixed),
        "quantized_bytes": sum(row["bytes"] for row in records),
        "fixed_bytes": sum(row["bytes"] for row in fixed),
        "quantized_matrices": len(records),
        "fixed_tensors": len(fixed),
        "native_buffers_constructed": True,
        "all_integer_roundtrips_exact": True,
        "serialized_file_bytes": None,
        "matrices": records,
        "fixed_parameters": fixed,
    }
    _write_json(output_dir / "payload.json", payload)
    return payload, {
        "pseudo_quantization_seconds": total_quant_seconds,
        "native_packing_seconds": total_pack_seconds,
        "bridge_and_hash_verification_seconds": total_bridge_seconds,
    }


def run(dataset, args):
    output_dir = Path(args.output_root) / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "results.json"
    if (
        destination.exists()
        and json.loads(destination.read_text()).get("status") == "completed"
        and not args.force
    ):
        raise FileExistsError(f"Completed AWQ run exists; use --force intentionally: {destination}")
    result = {
        "status": "running",
        "method": "AWQ",
        "dataset": dataset,
    }
    _write_json(destination, result)
    wall_start = time.perf_counter()
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES=1: this runner owns physical GPU1 only")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA device mapped to physical GPU1")
        source_commit = subprocess.check_output(
            ["git", "-C", str(AUTHOR), "rev-parse", "HEAD"], text=True
        ).strip()
        if source_commit != COMMIT:
            raise RuntimeError(f"Unpinned author repository: {source_commit}")
        changed = subprocess.check_output(
            ["git", "-C", str(AUTHOR), "diff", "--name-only", "HEAD"], text=True
        )
        if changed.strip():
            raise RuntimeError(f"Author source modifications detected: {changed}")
        torch.set_num_threads(4)
        torch.manual_seed(42)
        run_awq, pseudo_quantize_tensor, WQLinear, pack_intweight = author_imports()
        result["packing_self_tests"] = packer_self_test(pack_intweight)
        result["source"] = {
            "repository": "https://github.com/mit-han-lab/llm-awq",
            "commit": COMMIT,
            "paper": "https://arxiv.org/abs/2306.00978",
            "author_sources_unmodified": True,
            "runner_sha256": file_hash(Path(__file__)),
            "files": {
                str(path.relative_to(AUTHOR)): file_hash(path)
                for path in sorted((AUTHOR / "awq").rglob("*.py"))
            },
        }
        result["parameters"] = {
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
            "auto_scale": True,
            "mse_range": True,
            "scale_grid": 20,
            "clip_grid": 20,
            "clip_max_shrink": 0.5,
            "clip_token_sample": 512,
            "calibration_blocks": 4,
            "calibration_input_tokens": 512,
            "context_length": 128,
            "quantized_matrices": 224,
            "eval_batch_size": 1,
            "dtype": "float16",
            "attention": "sdpa",
            "seed": 42,
        }
        result["compatibility_adaptations"] = [
            "Optional awq_inference_engine extension placeholder prevents all native kernel calls.",
            "Only calibration data loader replaced with frozen 4x128 inputs; no retokenization or Pile data.",
            "LlamaDecoderLayer tensor return temporarily wrapped in tuple for authors' pre-4.57 caller; restored before evaluation.",
            "Author AWQ search, scaling, clipping, pseudo quantization, and native WQLinear.from_linear packing run unchanged.",
        ]
        result["environment"] = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "physical_gpu": 1,
            "gpu": torch.cuda.get_device_name(0),
            "visible_device": "cuda:0",
        }
        reference_dir = ROOT / f"results/llama2_7b_{dataset}"
        config = json.loads((reference_dir / "config.json").read_text())
        config["model"]["device"] = "cuda:0"
        model, tokenizer, model_metadata = load_model(config)
        result["model"] = model_metadata
        data, manifest, evidence = load_exact_data(reference_dir / "data", tokenizer, config)
        if {key: tuple(value.shape) for key, value in data.items()} != {
            "calibration": (4, 129),
            "validation": (4, 129),
            "test": (16, 129),
        }:
            raise RuntimeError("Unexpected common evaluation block dimensions")
        result["data"] = evidence
        result["token_hashes"] = evidence["input_hashes"]
        result["calibration_input_sha256"] = tensor_hash(data["calibration"][:, :-1])
        evaluator = Evaluator(model, batch_size=1)
        fp16 = evaluate_splits(evaluator, data)
        reference = next(
            row
            for row in json.loads((reference_dir / "baselines.json").read_text())
            if row["method"] == "FP16"
        )
        differences = {
            "validation": fp16["validation"]["loss"] - reference["validation_loss"],
            "test": fp16["test"]["loss"] - reference["loss"],
        }
        if any(abs(value) >= 1e-6 for value in differences.values()):
            raise RuntimeError(f"FP16 reference verification failed: {differences}")
        result["fp16_verification"] = {
            "status": "passed",
            "absolute_nll_tolerance": 1e-6,
            "nll_differences": differences,
            "metrics": fp16,
            "source_weights": "Same unmodified original HF model and pinned source revision",
            "resident_parameter_bytes": resident_parameter_bytes(model),
        }
        _write_json(destination, result)
        print(f"{dataset}: FP16 identity baseline verified {differences}", flush=True)
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        start = time.perf_counter()
        with exact_calibration_adapter(data["calibration"][:, :-1].contiguous()):
            awq_result = run_awq(
                model,
                tokenizer,
                w_bit=4,
                q_config={"zero_point": True, "q_group_size": 128},
                n_samples=4,
                seqlen=128,
                auto_scale=True,
                mse_range=True,
                calib_data="frozen_calibration",
            )
        torch.cuda.synchronize()
        search_seconds = time.perf_counter() - start
        cache_path = output_dir / "awq_search.pt"
        torch.save(awq_result, cache_path)
        result["search"] = {
            "seconds": search_seconds,
            "scale_entries": len(awq_result["scale"]),
            "clip_entries": len(awq_result["clip"]),
            "path": str(cache_path),
            "sha256": file_hash(cache_path),
            "bytes": cache_path.stat().st_size,
        }
        del awq_result
        _write_json(destination, result)
        payload, timings = quantize_pack_restore(model, pseudo_quantize_tensor, WQLinear, output_dir)
        result["payload"] = {
            key: value for key, value in payload.items() if key not in ("matrices", "fixed_parameters")
        }
        result["payload"]["details_path"] = str(output_dir / "payload.json")
        result["timings"] = {"awq_search_seconds": search_seconds, **timings}
        result["quantization_seconds"] = (
            search_seconds + timings["pseudo_quantization_seconds"] + timings["native_packing_seconds"]
        )
        result["quantization_timing_definition"] = (
            "Author scaling+clipping search, final pseudo quantization, and actual native WQLinear packing; excludes initial loading, FP16/evaluation, bridge/hash validation and search-cache serialization."
        )
        model.cuda()
        result.update(evaluate_splits(evaluator, data))
        result["evaluation_backend"] = (
            "Native AWQ int4 payload dequantized to FP16 nn.Linear in common Transformers SDPA Evaluator; native CUDA speed/VRAM is not measured."
        )
        result["dequantization"] = {
            "formula": "FP16(float32(unpacked_q) * float32(FP16_scale) + float32(FP16_scaled_zero))",
            "kernel_reference": "awq/kernels/csrc/quantization_new/gemm/gemm_cuda.cu (__hfma2)",
            "integer_roundtrip": "All 224 matrices exact against author from_linear codes",
            "not_identical_to_pseudo": "Native scaled_zero rounding is retained; primary metrics use native reconstruction.",
        }
        result["status"] = "completed"
        result["wall_seconds"] = time.perf_counter() - wall_start
        _write_json(destination, result)
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in ("dataset", "status", "validation", "test", "quantization_seconds")
                }
            ),
            flush=True,
        )
        del model, evaluator, tokenizer, data
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        result.update(
            status="failed", error=traceback.format_exc(), wall_seconds=time.perf_counter() - wall_start
        )
        _write_json(destination, result)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["wikitext2", "pg19"], default=["wikitext2", "pg19"])
    parser.add_argument("--output-root", default=str(ROOT / "results/external_baselines/awq"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        *_, packer = author_imports()
        print(json.dumps(packer_self_test(packer), indent=2))
        return
    for dataset in args.datasets:
        run(dataset, args)


if __name__ == "__main__":
    main()
