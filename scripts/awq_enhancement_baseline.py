#!/usr/bin/env python3
"""Official AWQ on frozen CA-MPQ-v2 data, with separate preparation/test phases.

Preparation never evaluates test. Native packed weights and altered fixed tensors
are retained in tmpfs so the test phase reloads exactly the frozen configuration.
CUDA_VISIBLE_DEVICES must identify one physical GPU explicitly; the caller owns
scheduling. Native CUDA inference kernels are not used in this HF quality study.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from adaptive_quant.artifacts import file_sha256 as file_hash, write_json as _write_json
from adaptive_quant.models import load_model
from adaptive_quant.evaluation import tensor_hash
from prepare_enhancement_data import verify_prepared
from awq_baseline import (
    AUTHOR,
    COMMIT,
    author_imports,
    exact_calibration_adapter,
    packer_self_test,
    tensor_digest,
    unpack_native,
)

SOURCES = (
    "scripts/awq_enhancement_baseline.py",
    "scripts/awq_baseline.py",
    "scripts/prepare_enhancement_data.py",
    "adaptive_quant/artifacts.py",
    "adaptive_quant/models.py",
)
PARAMETERS = {
    "bits": 4,
    "group_size": 128,
    "zero_point": True,
    "auto_scale": True,
    "mse_range": True,
    "scale_grid": 20,
    "clip_grid": 20,
    "clip_max_shrink": 0.5,
    "clip_token_sample": 512,
    "calibration_blocks": 32,
    "calibration_input_tokens": 16384,
    "context_length": 512,
    "quantized_matrices": 224,
    "eval_batch_size": 1,
    "dtype": "float16",
    "attention": "sdpa",
    "seed": 20261215,
}


def source_evidence():
    commit = subprocess.check_output(["git", "-C", str(AUTHOR), "rev-parse", "HEAD"], text=True).strip()
    if (
        commit != COMMIT
        or subprocess.check_output(
            ["git", "-C", str(AUTHOR), "diff", "--name-only", "HEAD"], text=True
        ).strip()
    ):
        raise ValueError("The pinned official AWQ source must remain unchanged")
    return {
        "repository": "https://github.com/mit-han-lab/llm-awq",
        "commit": COMMIT,
        "paper": "https://arxiv.org/abs/2306.00978",
        "author_files": {
            str(path.relative_to(AUTHOR)): file_hash(path) for path in sorted((AUTHOR / "awq").rglob("*.py"))
        },
        "adapter_files": {name: file_hash(ROOT / name) for name in SOURCES},
    }


def config_for(dataset):
    config = json.loads((ROOT / f"configs/llama2_7b_{dataset}.json").read_text())
    config["model"].update(
        device="cuda:0", name=str(ROOT / "models/llama2-7b"), dtype="float16", attn_implementation="sdpa"
    )
    return config


@torch.inference_mode()
def evaluate_blocks(model, blocks):
    """Same teacher-forced FP16/SDPA loss and per-block units as v2 selection."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses = []
    for row in blocks:
        logits = model(input_ids=row[None, :-1].to(model.device), use_cache=False).logits[0]
        losses.append(float(F.cross_entropy(logits.float(), row[1:].to(model.device))))
    torch.cuda.synchronize()
    loss = sum(losses) / len(losses)
    if not math.isfinite(loss):
        raise ValueError("Nonfinite common HF evaluation loss")
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "block_losses": losses,
        "tokens": int(len(blocks) * (blocks.shape[1] - 1)),
        "seconds": time.perf_counter() - started,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "input_tensor_sha256": tensor_hash(blocks[:, :-1]),
        "target_tensor_sha256": tensor_hash(blocks[:, 1:]),
    }


def buffer_metadata(name, value):
    return {
        "name": name,
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "bytes": value.numel() * value.element_size(),
        "sha256": tensor_digest(value),
    }


def write_checkpoint(path, payload):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen/native checkpoint {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return {"file": path.name, "sha256": file_hash(path), "serialized_bytes": path.stat().st_size}


def native_dequantize(buffers, rows, columns, device):
    codes = unpack_native(buffers["qweight"], rows, columns).to(device)
    groups = columns // 128
    scales = buffers["scales"].to(device)[:groups].T.float().unsqueeze(-1)
    zeros = buffers["scaled_zeros"].to(device)[:groups].T.float().unsqueeze(-1)
    # Exact half-FMA reconstruction from the actual native buffers. Products of
    # small integer q and half scales, and their sum with half zeros, fit FP32.
    restored = (codes.reshape(rows, groups, 128).float() * scales + zeros).half().reshape(rows, columns)
    if not torch.isfinite(restored).all():
        raise ValueError("Nonfinite AWQ native dequantization")
    return codes, restored


@torch.no_grad()
def quantize_and_store(model, native_dir, output, pseudo_quantize_tensor, WQLinear):
    names = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name.startswith("model.layers.")
    ]
    if len(names) != 224:
        raise ValueError("Expected all 224 original Llama2 projection matrices")
    quantized_names = {name + ".weight" for name, _ in names}
    fixed = {
        name: value.detach().cpu().contiguous().clone()
        for name, value in model.named_parameters()
        if name not in quantized_names
    }
    fixed_records = [buffer_metadata(name, value) for name, value in fixed.items()]
    started = time.perf_counter()
    files = [write_checkpoint(native_dir / "fixed_weights.pt", fixed)]
    checkpoint_seconds = time.perf_counter() - started
    del fixed
    records, block = [], {}
    quant_seconds = pack_seconds = bridge_seconds = 0.0
    for index, (name, module) in enumerate(names):
        module.cuda()
        torch.cuda.synchronize()
        started = time.perf_counter()
        pseudo, scales, zeros = pseudo_quantize_tensor(
            module.weight.data, n_bit=4, zero_point=True, q_group_size=128, get_scale_zp=True
        )
        module.weight.copy_(pseudo)
        torch.cuda.synchronize()
        quant_seconds += time.perf_counter() - started
        started = time.perf_counter()
        packed = WQLinear.from_linear(module, 4, 128, False, scales, zeros)
        torch.cuda.synchronize()
        pack_seconds += time.perf_counter() - started
        started = time.perf_counter()
        cpu_buffers = {key: value.detach().cpu().contiguous() for key, value in packed.state_dict().items()}
        codes, restored = native_dequantize(
            cpu_buffers, module.out_features, module.in_features, module.weight.device
        )
        expected = torch.round(
            (pseudo.reshape(module.out_features, -1, 128) + (zeros * scales).unsqueeze(-1))
            / scales.unsqueeze(-1)
        ).int()
        if not torch.equal(codes.reshape_as(expected), expected):
            raise ValueError(f"Official AWQ native integer roundtrip failed: {name}")
        module.weight.copy_(restored)
        buffers = [buffer_metadata(key, value) for key, value in cpu_buffers.items()]
        records.append(
            {
                "name": name,
                "shape": list(module.weight.shape),
                "buffers": buffers,
                "bytes": sum(row["bytes"] for row in buffers),
                "dequantized_weight_sha256": tensor_digest(restored),
                "integer_roundtrip_exact": True,
            }
        )
        block[name] = cpu_buffers
        module.cpu()
        del pseudo, scales, zeros, packed, codes, restored, expected, cpu_buffers
        torch.cuda.synchronize()
        bridge_seconds += time.perf_counter() - started
        if (index + 1) % 7 == 0:
            started = time.perf_counter()
            files.append(write_checkpoint(native_dir / f"block_{index // 7:02d}.pt", block))
            checkpoint_seconds += time.perf_counter() - started
            block.clear()
            print(f"AWQ native pack/store {index + 1}/224 matrices", flush=True)
    payload = {
        "format": "official AWQ interleaved WQLinear native buffers; altered fixed FP16 parameters",
        "total_bytes": sum(row["bytes"] for row in records + fixed_records),
        "quantized_bytes": sum(row["bytes"] for row in records),
        "fixed_bytes": sum(row["bytes"] for row in fixed_records),
        "quantized_matrices": len(records),
        "fixed_tensors": len(fixed_records),
        "matrices": records,
        "fixed_parameters": fixed_records,
        "files": files,
        "serialized_file_bytes": sum(row["serialized_bytes"] for row in files),
        "native_dir": str(native_dir),
        "native_buffers_constructed": True,
        "all_integer_roundtrips_exact": True,
        "dequantization": "FP16(FP32(q)*FP32(FP16_scale)+FP32(FP16_scaled_zero)); native half FMA semantics",
        "native_kernel_executed": False,
    }
    if payload["total_bytes"] != 3966246912:
        raise ValueError("Unexpected official AWQ W4/G128 payload accounting")
    _write_json(output / "payload.json", payload)
    _write_json(native_dir / "manifest.json", payload)
    return payload, {
        "pseudo_quantization_seconds": quant_seconds,
        "native_packing_seconds": pack_seconds,
        "bridge_and_hash_verification_seconds": bridge_seconds,
        "checkpoint_serialization_seconds": checkpoint_seconds,
    }


def verify_frozen(args, *, check_files=True):
    path = args.output / "frozen_awq.json"
    frozen = json.loads(path.read_text())
    if frozen["status"] != "frozen_before_test" or frozen["dataset"] != args.dataset:
        raise ValueError("Completed frozen AWQ configuration required")
    if frozen["data_manifest_sha256"] != file_hash(args.data / "data_manifest.json"):
        raise ValueError("Frozen data manifest changed")
    if frozen["parameters"] != PARAMETERS:
        raise ValueError("Frozen AWQ hyperparameters changed")
    if frozen["source"] != source_evidence():
        raise ValueError("AWQ author/adapter sources changed since freezing")
    if frozen["payload_sha256"] != file_hash(args.output / "payload.json"):
        raise ValueError("Frozen payload ledger changed")
    payload = json.loads((args.output / "payload.json").read_text())
    if file_hash(args.native_dir / "manifest.json") != frozen["payload_sha256"]:
        raise ValueError("Native checkpoint manifest differs from frozen payload")
    if len(payload["matrices"]) != 224 or not all(
        row["integer_roundtrip_exact"] for row in payload["matrices"]
    ):
        raise ValueError("Incomplete native integer roundtrip attestations")
    expected_names = {
        f"model.layers.{index}.{suffix}"
        for index in range(32)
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
    if {row["name"] for row in payload["matrices"]} != expected_names or len(
        payload["fixed_parameters"]
    ) != 67:
        raise ValueError("Frozen native matrix/fixed parameter coverage mismatch")
    for row in payload["matrices"]:
        rows, columns = row["shape"]
        padded_groups = math.ceil((columns // 128) / 8) * 8
        expected = {
            "qweight": ([rows // 4, columns], "torch.int16"),
            "scales": ([padded_groups, rows], "torch.float16"),
            "scaled_zeros": ([padded_groups, rows], "torch.float16"),
        }
        if {entry["name"] for entry in row["buffers"]} != set(expected):
            raise ValueError("Frozen native buffer coverage mismatch")
        for entry in row["buffers"]:
            shape, dtype = expected[entry["name"]]
            if entry["shape"] != shape or entry["dtype"] != dtype or entry["bytes"] != math.prod(shape) * 2:
                raise ValueError("Frozen native buffer shape/dtype/size mismatch")
        if row["bytes"] != sum(entry["bytes"] for entry in row["buffers"]):
            raise ValueError("Frozen native matrix byte accounting mismatch")
    total = sum(row["bytes"] for row in payload["matrices"] + payload["fixed_parameters"])
    if total != payload["total_bytes"] or total != frozen["payload_bytes"] or total != 3966246912:
        raise ValueError("Frozen native payload accounting mismatch")
    if (
        len(payload["files"]) != 33
        or sum(row["serialized_bytes"] for row in payload["files"]) != payload["serialized_file_bytes"]
    ):
        raise ValueError("Frozen native serialized checkpoint accounting mismatch")
    if file_hash(Path(frozen["search_cache"]["path"])) != frozen["search_cache"]["sha256"]:
        raise ValueError("Frozen AWQ search cache changed")
    if check_files:
        for record in payload["files"]:
            path = args.native_dir / record["file"]
            if (
                path.parent != args.native_dir
                or path.stat().st_size != record["serialized_bytes"]
                or file_hash(path) != record["sha256"]
            ):
                raise ValueError(f"Frozen native checkpoint mismatch: {path}")
    return frozen, payload


@torch.no_grad()
def restore_native(model, native_dir, payload):
    parameters, modules = dict(model.named_parameters()), dict(model.named_modules())
    fixed_names = {row["name"] for row in payload["fixed_parameters"]}
    quantized_names = {row["name"] + ".weight" for row in payload["matrices"]}
    if fixed_names & quantized_names or fixed_names | quantized_names != set(parameters):
        raise ValueError("Native checkpoint does not cover every HF parameter exactly once")
    fixed = torch.load(native_dir / "fixed_weights.pt", map_location="cpu", weights_only=True, mmap=True)
    if set(fixed) != fixed_names:
        raise ValueError("Fixed parameter checkpoint coverage mismatch")
    for row in payload["fixed_parameters"]:
        name, value = row["name"], fixed[row["name"]]
        if tuple(value.shape) != tuple(row["shape"]) or tensor_digest(value) != row["sha256"]:
            raise ValueError(f"Fixed AWQ parameter changed: {name}")
        parameters[name].copy_(value)
    del fixed
    restored_names = set()
    records = {row["name"]: row for row in payload["matrices"]}
    for block_index in range(32):
        block = torch.load(
            native_dir / f"block_{block_index:02d}.pt", map_location="cpu", weights_only=True, mmap=True
        )
        for name, buffers in block.items():
            if name in restored_names or name not in records:
                raise ValueError("Duplicate/unexpected native AWQ matrix")
            row, module = records[name], modules[name]
            if set(buffers) != {"qweight", "scales", "scaled_zeros"}:
                raise ValueError(f"Native AWQ buffer coverage mismatch: {name}")
            for record in row["buffers"]:
                if buffer_metadata(record["name"], buffers[record["name"]]) != record:
                    raise ValueError(f"Native AWQ buffer changed: {name}")
            codes, restored = native_dequantize(buffers, *row["shape"], module.weight.device)
            if tensor_digest(restored) != row["dequantized_weight_sha256"]:
                raise ValueError(f"Reloaded AWQ dequantized values differ: {name}")
            module.weight.copy_(restored)
            restored_names.add(name)
            del codes, restored
        del block
    if restored_names != set(records):
        raise ValueError("Missing native AWQ matrices")
    return {
        "strict_parameter_coverage": True,
        "fixed_tensors": len(fixed_names),
        "quantized_matrices": len(restored_names),
        "all_dequantized_weight_hashes_exact": True,
    }


def prepare(args, model, tokenizer, metadata, data, manifest):
    if (args.output / "frozen_awq.json").exists():
        raise FileExistsError("AWQ is already frozen; preserve it and use the test phase")
    if any(args.native_dir.glob("*.pt")):
        raise FileExistsError("Native checkpoint directory already contains tensors")
    status_path = args.output / "status.json"
    _write_json(status_path, {"status": "running", "phase": "preparation"})
    wall_started = time.perf_counter()
    source = source_evidence()
    run_awq, pseudo_quantize_tensor, WQLinear, packer = author_imports()
    self_tests = packer_self_test(packer)
    fp16 = {split: evaluate_blocks(model, data[split]) for split in ("search", "validation")}
    fp16_check = {"original_model_provenance": metadata, "metrics": fp16}
    shared_fp16 = args.output.parent / "fp16_validation.json"
    if shared_fp16.exists():
        reference = json.loads(shared_fp16.read_text())
        delta = fp16["validation"]["loss"] - reference["loss"]
        if abs(delta) >= 1e-6:
            raise ValueError(f"FP16 v2 validation reference differs by {delta}")
        fp16_check.update(
            shared_reference=str(shared_fp16),
            shared_reference_sha256=file_hash(shared_fp16),
            validation_nll_difference=delta,
            status="passed",
        )
    else:
        fp16_check["status"] = "original_FP16_measured; common_reference_not_yet_available"
    _write_json(args.output / "fp16_verification.json", fp16_check)
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    started = time.perf_counter()
    with exact_calibration_adapter(data["calibration"][:, :-1].contiguous()):
        search_cache = run_awq(
            model,
            tokenizer,
            w_bit=4,
            q_config={"zero_point": True, "q_group_size": 128},
            n_samples=32,
            seqlen=512,
            auto_scale=True,
            mse_range=True,
            calib_data="frozen_calibration",
        )
    torch.cuda.synchronize()
    search_seconds = time.perf_counter() - started
    cache_path = args.output / "awq_search.pt"
    torch.save(search_cache, cache_path)
    search_evidence = {
        "seconds": search_seconds,
        "scale_entries": len(search_cache["scale"]),
        "clip_entries": len(search_cache["clip"]),
        "sha256": file_hash(cache_path),
        "path": str(cache_path),
    }
    del search_cache
    payload, timings = quantize_and_store(
        model, args.native_dir, args.output, pseudo_quantize_tensor, WQLinear
    )
    model.cuda()
    measured = {split: evaluate_blocks(model, data[split]) for split in ("search", "validation")}
    # Reload all actual serialized native buffers and require every dequantized
    # parameter hash to match the evaluated model before freezing the baseline.
    reload_started = time.perf_counter()
    restore_evidence = restore_native(model, args.native_dir, payload)
    reloaded_validation = evaluate_blocks(model, data["validation"])
    delta = reloaded_validation["loss"] - measured["validation"]["loss"]
    if delta != 0.0 or reloaded_validation["block_losses"] != measured["validation"]["block_losses"]:
        raise ValueError(f"Reloaded native AWQ validation identity failed: {delta}")
    timings["checkpoint_reload_verification_seconds"] = time.perf_counter() - reload_started
    if source_evidence() != source:
        raise ValueError("AWQ author/adapter sources changed while preparation was running")
    frozen = {
        "status": "frozen_before_test",
        "method": "AWQ_W4_G128",
        "dataset": args.dataset,
        "source": source,
        "parameters": PARAMETERS,
        "model": metadata,
        "data_manifest_sha256": file_hash(args.data / "data_manifest.json"),
        "token_hashes": {split: entry["tensor_sha256"] for split, entry in manifest["splits"].items()},
        "calibration_input_sha256": tensor_hash(data["calibration"][:, :-1]),
        "payload_bytes": payload["total_bytes"],
        "payload_sha256": file_hash(args.output / "payload.json"),
        "serialized_native_bytes": payload["serialized_file_bytes"],
        "native_dir": str(args.native_dir),
        "fp16_verification": fp16_check,
        "search_cache": search_evidence,
        "search": measured["search"],
        "validation": measured["validation"],
        "timings": {"awq_search_seconds": search_seconds, **timings},
        "quantization_seconds": search_seconds
        + timings["pseudo_quantization_seconds"]
        + timings["native_packing_seconds"],
        "quantization_timing_definition": "Author AWQ scaling/clipping search + final pseudo quantization + actual native packing; checkpoint I/O, bridge/hash/reload verification and evaluation excluded and reported separately.",
        "native_reload_verification": {
            **restore_evidence,
            "validation_nll_difference": delta,
            "per_block_losses_identical": True,
        },
        "packing_self_tests": self_tests,
        "test_access": "No test loss or test forward was used. Test requires a separate invocation and a complete experiment selection freeze.",
        "evaluation_backend": "Native AWQ packed payload reconstructed as FP16 Linear in common HF SDPA; native CUDA runtime was not measured.",
        "compatibility_adaptations": [
            "Exact32x512 frozen calibration loader",
            "Temporary tuple-return wrapper for modern Transformers LlamaDecoderLayer",
            "Native kernel imports disabled; author search/scale/clip/pseudo/packer unchanged",
        ],
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "gpu": torch.cuda.get_device_name(0),
            "timing_conditions": "Shared GPU and host: concurrent GPTQ-bank preparation and external baseline workloads; times are not isolated benchmarks.",
        },
        "wall_seconds": time.perf_counter() - wall_started,
    }
    _write_json(args.output / "frozen_awq.json", frozen)
    _write_json(status_path, {"status": "frozen_before_test", "phase": "awaiting_separate_test"})
    print(
        json.dumps(
            {
                key: frozen[key]
                for key in ("status", "dataset", "payload_bytes", "quantization_seconds", "validation")
            }
        ),
        flush=True,
    )


def test(args, model, metadata, data):
    if (args.output / "test_results.json").exists():
        raise FileExistsError("Preserving the existing frozen-baseline test measurement")
    if args.experiment_freeze is None:
        raise ValueError(
            "--experiment-freeze is required: all competing selections must be frozen before test"
        )
    external = json.loads(args.experiment_freeze.read_text())
    if (
        external.get("status") != "frozen_before_test"
        or external.get("dataset") != args.dataset
        or external.get("data_manifest_sha256") != file_hash(args.data / "data_manifest.json")
    ):
        raise ValueError("Overall experiment freeze is absent or incompatible")
    if not external.get("selections"):
        raise ValueError("Overall freeze contains no competing selected configurations")
    for name, digest in external.get("source_hashes", {}).items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"Overall experiment source changed after freezing: {name}")
    for selection in external["selections"]:
        if file_hash(ROOT / selection["selection_file"]) != selection["selection_sha256"]:
            raise ValueError("A competing selected configuration changed after freezing")
    frozen, payload = verify_frozen(args)
    for key in ("source_revision", "dtype", "attention_implementation", "parameter_count", "vocabulary_size"):
        if metadata.get(key) != frozen["model"].get(key):
            raise ValueError(f"Model identity changed since AWQ freezing: {key}")
    fp16 = evaluate_blocks(model, data["test"])
    restore_evidence = restore_native(model, args.native_dir, payload)
    validation = evaluate_blocks(model, data["validation"])
    if validation["block_losses"] != frozen["validation"]["block_losses"]:
        raise ValueError("Frozen native AWQ validation predictions changed before test")
    measured = evaluate_blocks(model, data["test"])
    result = {
        "status": "completed",
        "method": "AWQ_W4_G128",
        "dataset": args.dataset,
        "frozen_awq_sha256": file_hash(args.output / "frozen_awq.json"),
        "experiment_freeze_path": str(args.experiment_freeze),
        "experiment_freeze_sha256": file_hash(args.experiment_freeze),
        "data_manifest_sha256": frozen["data_manifest_sha256"],
        "payload_bytes": frozen["payload_bytes"],
        "validation": validation,
        "test": measured,
        "fp16_test": fp16,
        "native_reload_verification": restore_evidence,
        "quantization_seconds": frozen["quantization_seconds"],
        "evaluation_backend": frozen["evaluation_backend"],
    }
    _write_json(args.output / "test_results.json", result)
    _write_json(args.output / "status.json", {"status": "completed", "phase": "test_completed"})
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["wikitext2", "pg19"], default="wikitext2")
    parser.add_argument("--phase", choices=["prepare", "test", "audit"], default="prepare")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--experiment-freeze", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    args.data = (args.data or ROOT / "data/ca_mpq_v2" / args.dataset).resolve()
    args.output = (args.output or ROOT / "results/ca_mpq_v2" / args.dataset / "awq").resolve()
    args.native_dir = (args.native_dir or Path("/dev/shm/ca-mpq-v2") / args.dataset / "awq").resolve()
    torch.set_num_threads(4)
    if args.self_test:
        _, quantize, WQLinear, packer = author_imports()
        print(json.dumps(packer_self_test(packer)))
        module = torch.nn.Linear(128, 8, bias=False, dtype=torch.float16)
        pseudo, scales, zeros = quantize(
            module.weight.data, n_bit=4, zero_point=True, q_group_size=128, get_scale_zp=True
        )
        module.weight.data = pseudo
        packed = WQLinear.from_linear(module, 4, 128, False, scales, zeros)
        codes, restored = native_dequantize(packed.state_dict(), 8, 128, "cpu")
        assert restored.dtype == torch.float16 and torch.isfinite(restored).all()
        assert torch.equal(
            codes.reshape(8, 1, 128),
            torch.round(
                (pseudo.reshape(8, 1, 128) + (zeros * scales).unsqueeze(-1)) / scales.unsqueeze(-1)
            ).int(),
        )
        print("CPU native AWQ pack/dequant test passed")
        return
    if args.phase == "audit":
        frozen, payload = verify_frozen(args)
        audit_result = {
            "status": "passed",
            "dataset": args.dataset,
            "frozen_awq_sha256": file_hash(args.output / "frozen_awq.json"),
            "payload_bytes": payload["total_bytes"],
            "native_checkpoint_files_verified": len(payload["files"]),
            "native_integer_roundtrip_records_checked": len(payload["matrices"]),
            "checkpoint_reload_verification": frozen["native_reload_verification"],
            "test_accessed_by_audit": False,
        }
        _write_json(args.output / "audit.json", audit_result)
        print(json.dumps(audit_result))
        return
    if not args.native_dir.is_relative_to(Path("/dev/shm")):
        raise ValueError("Native AWQ checkpoints must use /dev/shm; persistent workspace disk is limited")
    if args.phase == "prepare" and shutil.disk_usage("/dev/shm").free < 4_500_000_000:
        raise RuntimeError("Not enough tmpfs capacity for the native AWQ checkpoint")
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1")
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("An explicitly scheduled single physical GPU0 orGPU1 is required")
    args.output.mkdir(parents=True, exist_ok=True)
    args.native_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(PARAMETERS["seed"])
    model, tokenizer, metadata = load_model(config_for(args.dataset))
    data, manifest = verify_prepared(args.data, tokenizer)
    if metadata["parameter_count"] != 6738415616:
        raise ValueError("Expected original Llama2 7B")
    try:
        if args.phase == "prepare":
            prepare(args, model, tokenizer, metadata, data, manifest)
        else:
            test(args, model, metadata, data)
    except Exception as error:
        _write_json(
            args.output / "status.json",
            {"status": "failed", "phase": args.phase, "error": repr(error)},
        )
        raise


if __name__ == "__main__":
    main()
