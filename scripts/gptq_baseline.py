#!/usr/bin/env python3
"""Run the official IST-DASLab GPTQ algorithm under the common HF protocol.

No quantization algorithm is reimplemented here. GPTQ and Quantizer are imported
unchanged from the pinned upstream checkout. This adapter supplies calibration
activations to modern HF Llama decoder blocks, then evaluates the upstream
dequantized weights through the shared Evaluator.

The upstream repository has no grouped 4-bit checkpoint exporter. We therefore
measure an explicitly *standardized* packed representation: two 4-bit codes per
byte, float32 scale and uint8 zero per original contiguous group of 128 columns.
Static groups plus inverse permutation in upstream fasterquant mean no g_idx is
needed. Each packed matrix is reconstructed and compared bit-for-bit with the
upstream FP16 result before it is released; this is not a native GPTQ checkpoint.

Example: CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/gptq_baseline.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import transformers

from adaptive_quant.artifacts import file_sha256 as sha256_file, write_json
from adaptive_quant.evaluation import Evaluator, resident_parameter_bytes, tensor_hash
from adaptive_quant.gptq_bank import SEQUENTIAL_GROUPS, UPSTREAM_COMMIT as PINNED_COMMIT, calibration_hooks
from adaptive_quant.models import load_model

UPSTREAM = ROOT / "vendor/gptq"


def import_upstream():
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if commit != PINNED_COMMIT:
        raise ValueError(f"Unexpected GPTQ source commit: {commit}")
    dirty = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "diff", "--", "gptq.py", "quant.py", "llama.py"], text=True
    )
    if dirty:
        raise ValueError("Official GPTQ source files have been modified")
    sys.path.insert(0, str(UPSTREAM))
    gptq = importlib.import_module("gptq")
    quant = importlib.import_module("quant")
    return (
        gptq.GPTQ,
        quant.Quantizer,
        {
            "repository": "https://github.com/IST-DASLab/gptq",
            "paper": "https://arxiv.org/abs/2210.17323",
            "paper_title": "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers",
            "commit": commit,
            "upstream_algorithm_modified": False,
            "source_hashes": {
                name: sha256_file(UPSTREAM / name) for name in ("gptq.py", "quant.py", "llama.py", "LICENSE")
            },
            "adapter_sha256": sha256_file(__file__),
            "adapter_changes": [
                "Modern HF decoder keyword arguments and tensor output handling",
                "Existing prepared calibration tensors and common HF Evaluator",
                "Observe every static group scale/zero; verify standardized packed representation",
            ],
        },
    )


class CapturedInput(Exception):
    pass


@torch.no_grad()
def capture_first_block(model, blocks):
    records = []

    def capture(module, args, kwargs):
        records.append((args[0].detach(), kwargs.copy()))
        raise CapturedInput

    handle = model.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for row in blocks:
            try:
                model(input_ids=row[None, :-1].to(model.device), use_cache=False)
            except CapturedInput:
                pass
    finally:
        handle.remove()
    if len(records) != len(blocks):
        raise RuntimeError("Not all calibration blocks were captured")
    return records


def block_forward(layer, hidden, kwargs):
    result = layer(hidden, **kwargs)
    return result[0] if isinstance(result, tuple) else result


def tensor_bytes(value):
    return value.numel() * value.element_size()


@torch.no_grad()
def pack_and_verify(weight, scales, zeros, group_size):
    """Measure actual packed tensors and verify exact FP16 reconstruction."""
    rows, columns = weight.shape
    if columns % group_size:
        raise ValueError("This adapter expects complete static groups")
    scales = torch.stack(scales, dim=1).contiguous()
    zeros = torch.stack(zeros, dim=1).to(torch.uint8).contiguous()
    work = weight.detach().float().reshape(rows, columns // group_size, group_size)
    code = torch.round(work / scales[:, :, None]) + zeros[:, :, None]
    if code.min() < 0 or code.max() > 15:
        raise ValueError("Upstream quantized weights cannot be represented by 4-bit codes")
    code = code.to(torch.uint8).flatten()
    packed = (code[0::2] | (code[1::2] << 4)).cpu()
    scales_cpu, zeros_cpu = scales.cpu(), zeros.cpu()
    # Reconstruct from the actual packed byte buffer, not the pre-pack codes.
    packed_gpu = packed.to(weight.device)
    unpacked = torch.stack((packed_gpu & 15, packed_gpu >> 4), dim=1).flatten()
    restored = (
        ((unpacked.reshape_as(work).float() - zeros[:, :, None].float()) * scales[:, :, None])
        .reshape_as(weight)
        .to(weight.dtype)
    )
    if not torch.equal(restored, weight):
        raise ValueError(f"Packed GPTQ reconstruction mismatch: {(restored-weight).abs().max().item()}")
    return {
        "shape": list(weight.shape),
        "bits": 4,
        "group_size": group_size,
        "codes_bytes": tensor_bytes(packed),
        "scales_bytes": tensor_bytes(scales_cpu),
        "zero_points_bytes": tensor_bytes(zeros_cpu),
        "g_idx_bytes": 0,
        "total_bytes": sum(tensor_bytes(t) for t in (packed, scales_cpu, zeros_cpu)),
        "codes_sha256": tensor_hash(packed),
        "scales_sha256": tensor_hash(scales_cpu),
        "zero_points_sha256": tensor_hash(zeros_cpu),
        "dequantized_fp16_sha256": tensor_hash(weight),
        "exact_fp16_roundtrip": True,
    }


@torch.no_grad()
def quantize_model(model, blocks, GPTQ, Quantizer, output_dir, status):
    """Original true-sequential orchestration, with observation-only hooks."""
    # Record static-grid parameters from the actual upstream find_params calls,
    # including calls on Quantizer instances copied by fasterquant. No separate
    # recalculation of scale or zero is used for reported payloads.
    original_find = Quantizer.find_params
    observed = []

    def observe(self, x, weight=False):
        value = original_find(self, x, weight=weight)
        if weight and x.ndim == 2 and x.shape[1] == 128:
            observed.append((self.scale.detach().flatten().clone(), self.zero.detach().flatten().clone()))
        return value

    Quantizer.find_params = observe
    matrices = {}
    algorithm_seconds = 0.0
    packing_seconds = 0.0
    torch.cuda.synchronize()
    begin = time.perf_counter()
    try:
        records = capture_first_block(model, blocks)
        for index, layer in enumerate(model.model.layers):
            block_started = time.perf_counter()
            modules = dict(layer.named_modules())
            for names in SEQUENTIAL_GROUPS:
                jobs = {}
                for name in names:
                    jobs[name] = GPTQ(modules[name])
                    jobs[name].quantizer = Quantizer()
                    jobs[name].quantizer.configure(4, perchannel=True, sym=False, mse=False)
                with calibration_hooks(modules, jobs):
                    for hidden, kwargs in records:
                        block_forward(layer, hidden, kwargs)
                for name in names:
                    full_name = f"model.layers.{index}.{name}"
                    print(f"GPTQ {full_name}", flush=True)
                    observed.clear()
                    torch.cuda.synchronize()
                    quant_begin = time.perf_counter()
                    jobs[name].fasterquant(
                        blocksize=128,
                        percdamp=0.01,
                        groupsize=128,
                        actorder=True,
                        static_groups=True,
                    )
                    torch.cuda.synchronize()
                    algorithm_seconds += time.perf_counter() - quant_begin
                    expected = modules[name].weight.shape[1] // 128
                    if len(observed) != expected:
                        raise ValueError(f"Expected {expected} original static grids, got {len(observed)}")
                    packing_begin = time.perf_counter()
                    matrices[full_name] = pack_and_verify(
                        modules[name].weight,
                        [pair[0] for pair in observed],
                        [pair[1] for pair in observed],
                        128,
                    )
                    torch.cuda.synchronize()
                    packing_seconds += time.perf_counter() - packing_begin
                    observed.clear()
                    jobs[name].free()
                del jobs
            records = [(block_forward(layer, hidden, kwargs), kwargs) for hidden, kwargs in records]
            torch.cuda.synchronize()
            status.update(
                completed_blocks=index + 1,
                completed_matrices=len(matrices),
                last_block_seconds=time.perf_counter() - block_started,
                elapsed_quantization_seconds=time.perf_counter() - begin,
            )
            write_json(output_dir / "run_status.json", status)
            write_json(output_dir / "packed_matrix_manifest.json", matrices)
            print(f"Completed block {index + 1}/32", flush=True)
    finally:
        Quantizer.find_params = original_find
    torch.cuda.synchronize()
    return matrices, {
        "quantization_seconds": time.perf_counter() - begin,
        "upstream_fasterquant_seconds": algorithm_seconds,
        "packing_and_verification_seconds": packing_seconds,
        "time_scope": "Calibration activation capture, Hessian collection, upstream GPTQ, real packing/roundtrip/hash; excludes model load and quality evaluation",
    }


def load_blocks(corpus):
    data_dir = ROOT / f"results/llama2_7b_{corpus}/data"
    manifest = json.loads((data_dir / "data_manifest.json").read_text())
    blocks, hashes = {}, {}
    for split, expected_rows in (("calibration", 4), ("validation", 4), ("test", 16)):
        value = torch.load(data_dir / f"{split}.pt", map_location="cpu", weights_only=True)
        if value.shape != (expected_rows, 129):
            raise ValueError(f"Unexpected {split} shape: {value.shape}")
        digest = tensor_hash(value)
        if digest != manifest["splits"][split]["tensor_sha256"]:
            raise ValueError(f"Token hash mismatch: {corpus}/{split}")
        blocks[split], hashes[split] = value, digest
    return blocks, hashes


def fixed_weight_records(model):
    quantized_names = {
        f"model.layers.{i}.{n}.weight" for i in range(32) for group in SEQUENTIAL_GROUPS for n in group
    }
    return {
        name: {
            "bytes": tensor_bytes(value),
            "sha256": tensor_hash(value),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        for name, value in model.state_dict().items()
        if name not in quantized_names
    }


def run(corpus, output_root, GPTQ, Quantizer, source):
    output_dir = output_root / corpus
    if (output_dir / "results.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing result {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "status": "running",
        "dataset": corpus,
        "phase": "loading",
        "completed_blocks": 0,
        "completed_matrices": 0,
    }
    write_json(output_dir / "run_status.json", status)
    try:
        blocks, hashes = load_blocks(corpus)
        config = json.loads((ROOT / f"configs/llama2_7b_{corpus}.json").read_text())
        config["model"]["device"] = "cuda:0"
        config["model"]["name"] = str(ROOT / "models/llama2-7b")
        model, tokenizer, metadata = load_model(config)
        if len(model.model.layers) != 32 or metadata["parameter_count"] != 6738415616:
            raise ValueError("Expected original Llama 2 7B")
        evaluator = Evaluator(model, batch_size=1)
        fixed_before = fixed_weight_records(model)
        fp16 = {split: evaluator.evaluate(blocks[split]).to_dict() for split in ("validation", "test")}
        reference = next(
            row
            for row in json.loads((ROOT / f"results/llama2_7b_{corpus}/baselines.json").read_text())
            if row["method"] == "FP16"
        )
        differences = {
            "validation_nll_abs_difference": abs(fp16["validation"]["loss"] - reference["validation_loss"]),
            "test_nll_abs_difference": abs(fp16["test"]["loss"] - reference["loss"]),
        }
        if max(differences.values()) > 1e-6:
            raise ValueError(f"FP16 common-evaluator identity failed: {differences}")
        write_json(
            output_dir / "fp16_verification.json",
            {
                "passed": True,
                **differences,
                "tolerance": 1e-6,
                "measured": fp16,
            },
        )
        print(f"{corpus}: FP16 verified {differences}", flush=True)
        status["phase"] = "quantizing"
        write_json(output_dir / "run_status.json", status)
        matrices, times = quantize_model(model, blocks["calibration"], GPTQ, Quantizer, output_dir, status)
        if len(matrices) != 224:
            raise ValueError("Not all 224 matrices were quantized")
        fixed_after = fixed_weight_records(model)
        if fixed_before != fixed_after:
            raise ValueError("GPTQ changed non-quantized tensors")
        status["phase"] = "evaluating"
        write_json(output_dir / "run_status.json", status)
        evaluations = {split: evaluator.evaluate(blocks[split]).to_dict() for split in ("validation", "test")}
        components = {
            key: sum(record[key] for record in matrices.values())
            for key in ("codes_bytes", "scales_bytes", "zero_points_bytes", "g_idx_bytes")
        }
        components["fixed_weights_bytes"] = sum(record["bytes"] for record in fixed_before.values())
        result = {
            "status": "completed",
            "method": "GPTQ",
            "dataset": corpus,
            "source": source,
            "model": metadata,
            "parameters": {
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
                "excluded": ["embeddings", "lm_head", "norms"],
                "seed": 42,
            },
            "protocol": {
                "sequence_length": 128,
                "batch_size": 1,
                "calibration_input_tokens": 512,
                "validation_target_tokens": 512,
                "test_target_tokens": 2048,
                "attention": "sdpa",
                "dtype": "float16",
                "calibration_selection": "same four prepared train blocks, input_ids=blocks[:, :-1]",
                "target_alignment": "logits(blocks[:, :-1]) -> blocks[:, 1:]",
                "note": "Small common calibration; not the paper's standard calibration budget",
            },
            "token_hashes": hashes,
            "fp16_verification": {"passed": True, **differences, "measured": fp16},
            "validation": evaluations["validation"],
            "test": evaluations["test"],
            "payload": {
                "total_bytes": sum(components.values()),
                **components,
                "representation": "standardized_packed_4bit_fp32_scale_uint8_zero_static_groups",
                "source_of_scales_zeros": "Observed actual upstream Quantizer.find_params calls inside fasterquant",
                "group_mapping": "Original contiguous groups; upstream inverse activation-order permutation restores original columns, so g_idx is implicit",
                "measurement": "Actual packed tensors allocated for every matrix and counted by numel*element_size",
                "all_224_exact_fp16_roundtrip": True,
                "native_gptq_checkpoint": False,
                "checkpoint_saved": False,
                "container_overhead_included": False,
            },
            "fixed_weights_unchanged": True,
            "fixed_weights_manifest": fixed_before,
            "resident_parameter_bytes": resident_parameter_bytes(model),
            **times,
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "physical_gpu_index": 0,
                "intraop_threads": torch.get_num_threads(),
            },
            "limitations": [
                "No native quantized-kernel throughput or VRAM claim",
                "512 calibration tokens and 2048 test tokens; no full benchmark claim",
                "Standardized packed payload, not a saved native GPTQ checkpoint",
            ],
        }
        write_json(output_dir / "results.json", result)
        status.update(status="completed", phase="completed")
        write_json(output_dir / "run_status.json", status)
        print(
            f"RESULT {corpus}: {json.dumps(evaluations)} payload={result['payload']['total_bytes']}",
            flush=True,
        )
        del evaluator, model, tokenizer
        torch.cuda.empty_cache()
    except Exception:
        status.update(status="failed", traceback=traceback.format_exc())
        write_json(output_dir / "run_status.json", status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["wikitext2", "pg19"], choices=["wikitext2", "pg19"])
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/external_baselines/gptq")
    parser.add_argument(
        "--preflight", action="store_true", help="Check sources and data without loading a model"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    GPTQ, Quantizer, source = import_upstream()
    if args.preflight:
        data = {name: load_blocks(name)[1] for name in args.datasets}
        print(json.dumps({"source": source, "token_hashes": data}, indent=2))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=0 to use only the assigned physical GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required")
    for corpus in args.datasets:
        run(corpus, args.output_root, GPTQ, Quantizer, source)


if __name__ == "__main__":
    main()
