#!/usr/bin/env python3
"""Official llama.cpp Automatic on new CA-MPQ-v2 data, frozen before test.

convert is CPU-only. prepare requires one explicitly scheduled CUDA device;
test reloads frozen GGUF files and requires the completed competing selection
freeze. Temporary models are kept in a task-specific /dev/shm directory.
"""

from __future__ import annotations

import argparse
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
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from adaptive_quant.evaluation import tensor_hash
from adaptive_quant.models import load_model
from prepare_enhancement_data import verify_prepared
from llama_cpp_benchmark import digest, run_command, write_json
from evaluate_gguf_hf import apply_gguf, gguf

AUTHOR = ROOT / "vendor/llama.cpp"
COMMIT = "17cc84664dc95481dbd1dd3bf207a67a81261269"
REVISION = "01c7f73d771dfac7d292323805ebc428287df4f9"
W4_BYTES = 4015792128
RATIOS = (1.0, 0.95, 0.90)
PARAMETERS = {
    "context_length": 512,
    "calibration_chunks": 32,
    "native_calibration_positions": 16384,
    "batch_size": 512,
    "micro_batch_size": 512,
    "threads": 4,
    "gpu_layers": 99,
    "budget_ratios": list(RATIOS),
    "reference_W4_payload_bytes": W4_BYTES,
    "selection": "one official Automatic allocation per preregistered byte ceiling",
    "eval_batch_size": 1,
    "dtype": "float16",
    "attention": "sdpa",
    "seed": 20261215,
}
SOURCES = (
    "scripts/llama_enhancement_baseline.py",
    "scripts/llama_cpp_benchmark.py",
    "scripts/evaluate_gguf_hf.py",
    "scripts/prepare_enhancement_data.py",
    "adaptive_quant/artifacts.py",
    "adaptive_quant/models.py",
    "docs/ca_mpq_v2_external_protocol.md",
)
CALIBRATION_CAVEAT = (
    "Each of the 32 frozen calibration rows contributes its first512 input tokens, "
    "decoded without cleanup; fragments are joined by two newlines. Official "
    "llama-imatrix retokenizes the text, rechunks it and inserts/replaces BOS. "
    "Its 32x512 positions are NOT exact HF calibration token IDs or document "
    "boundaries. Only calibration/train fragments are used. HF validation/test "
    "use the exact original frozen token tensors and document boundaries."
)


def model_identity(metadata):
    return {
        key: metadata[key]
        for key in ("source_revision", "dtype", "attention_implementation", "parameter_count")
    }


def config_for(dataset):
    config = json.loads((ROOT / f"configs/llama2_7b_{dataset}.json").read_text())
    config["model"].update(
        device="cuda:0", name=str(ROOT / "models/llama2-7b"), dtype="float16", attn_implementation="sdpa"
    )
    return config


def source_evidence(args):
    commit = subprocess.check_output(["git", "-C", str(AUTHOR), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(AUTHOR), "diff", "--name-only", "HEAD"], text=True
    ).strip()
    if commit != COMMIT or changes:
        raise ValueError("The pinned official llama.cpp source must remain unchanged")
    native = [args.bin_dir / name for name in ("llama-imatrix", "llama-quantize")]
    native += sorted(
        path for path in args.bin_dir.glob("lib*.so*") if path.is_file() and not path.is_symlink()
    )
    return {
        "repository": "https://github.com/ggml-org/llama.cpp",
        "commit": COMMIT,
        "native_binaries": {str(path.relative_to(AUTHOR)): digest(path) for path in native},
        "adapter_sources": {name: digest(ROOT / name) for name in SOURCES},
        "model_config_sha256": digest(ROOT / "models/llama2-7b/config.json"),
        "model_provenance_sha256": digest(ROOT / "models/llama2-7b/download_provenance.json"),
    }


def native_paths(args):
    return {
        "f16": args.shared_f16,
        "imatrix": args.native_dir / "imatrix.gguf",
        "state": args.native_dir / "automatic.bpw_state",
        **{f"automatic_{ratio:.2f}": args.native_dir / f"automatic_{ratio:.2f}.gguf" for ratio in RATIOS},
    }


def make_calibration_text(args, data, tokenizer):
    rows = data["calibration"]
    if tuple(rows.shape) != (32, 513):
        raise ValueError("Expected the frozen 32x513 calibration rows")
    fragments = [
        tokenizer.decode(row[:-1].tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for row in rows
    ]
    text = "\n\n".join(fragments) + "\n"
    path = args.output / "calibration_native.txt"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Existing native calibration text differs from frozen train inputs")
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    # This diagnostic is not represented as the native llama.cpp token count.
    retokenized = len(tokenizer.encode(text, add_special_tokens=False))
    if retokenized < PARAMETERS["native_calibration_positions"]:
        raise ValueError("Decoded calibration text is too short; no repetition/padding is allowed")
    return {
        "path": str(path),
        "sha256": digest(path),
        "source_split": "calibration",
        "source_rows": 32,
        "source_input_tokens": 16384,
        "source_input_sha256": tensor_hash(rows[:, :-1]),
        "source_row_sha256": tensor_hash(rows),
        "HF_retokenized_text_tokens_without_special_tokens": retokenized,
        "HF_retokenization_is_native_count": False,
        "caveat": CALIBRATION_CAVEAT,
    }


def register(args, data, manifest, tokenizer):
    calibration = make_calibration_text(args, data, tokenizer)
    registration = {
        "dataset": args.dataset,
        "parameters": PARAMETERS,
        "source": source_evidence(args),
        "data_manifest_sha256": digest(args.data / "data_manifest.json"),
        "token_hashes": {split: row["tensor_sha256"] for split, row in manifest["splits"].items()},
        "native_dir": str(args.native_dir),
        "calibration": calibration,
        "test_policy": "No test loss before frozen configurations; separate explicit test phase",
    }
    path = args.output / "preregistration.json"
    if path.exists():
        saved = json.loads(path.read_text())
        saved.pop("registered_at", None)
        if saved != registration:
            raise ValueError("Existing Automatic preregistration differs; refusing resume")
        return saved
    write_json(path, registration)
    return registration


def run_stage(args, name, argv, output):
    """Resume only a complete stage with an unchanged, hashed output."""
    record_path = args.output / "stages" / f"{name}.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if (
            record["status"] != "completed"
            or record["argv"] != argv
            or record["preregistration_sha256"] != digest(args.output / "preregistration.json")
            or not output.is_file()
            or record["output_sha256"] != digest(output)
        ):
            raise ValueError(f"Existing native stage cannot be resumed safely: {name}")
        return record
    if output.exists():
        raise FileExistsError(f"Refusing an untracked native output: {output}")
    record = run_command(argv, args.output / "raw" / name, args.timeout_seconds)
    record.update(stage=name, preregistration_sha256=digest(args.output / "preregistration.json"))
    if record["status"] == "completed" and output.is_file():
        record.update(
            output_path=str(output), output_sha256=digest(output), output_bytes=output.stat().st_size
        )
    else:
        record["status"] = "failed"
    write_json(record_path, record)
    if record["status"] != "completed":
        raise RuntimeError(f"Native stage failed: {name}; see {args.output / 'raw'}")
    print(f"Completed {name}: {record['elapsed_seconds']:.2f}s", flush=True)
    return record


def convert(args):
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/llama2-7b", local_files_only=True)
    data, manifest = verify_prepared(args.data, tokenizer)
    registration = register(args, data, manifest, tokenizer)
    paths = native_paths(args)
    # One original GGUF is shared across corpora; it is independent of every
    # calibration/text/quality measurement. A receipt prevents adopting an
    # arbitrary pre-existing file or creating a second13.5GB copy.
    receipt = paths["f16"].parent / "conversion.json"
    source = {
        "author_commit": COMMIT,
        "converter_sha256": digest(AUTHOR / "convert_hf_to_gguf.py"),
        "model_config_sha256": registration["source"]["model_config_sha256"],
        "model_provenance_sha256": registration["source"]["model_provenance_sha256"],
    }
    argv = [
        sys.executable,
        str(AUTHOR / "convert_hf_to_gguf.py"),
        str(ROOT / "models/llama2-7b"),
        "--outfile",
        str(paths["f16"]),
        "--outtype",
        "f16",
    ]
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if (
            record["status"] != "completed"
            or record["argv"] != argv
            or record["source"] != source
            or not paths["f16"].is_file()
            or digest(paths["f16"]) != record["output_sha256"]
        ):
            raise ValueError("The shared original FP16 GGUF receipt/file changed")
        record.pop("completed_at", None)
        record["shared_conversion_reused"] = True
    else:
        if paths["f16"].exists():
            raise FileExistsError("Refusing an untracked shared original FP16 GGUF")
        if shutil.disk_usage(paths["f16"].parent).free < 15 * 1024**3:
            raise RuntimeError("Not enough tmpfs space for the new original FP16 GGUF")
        record = run_command(argv, paths["f16"].parent / "conversion", args.timeout_seconds)
        record.update(source=source, shared_conversion_reused=False)
        if record["status"] == "completed" and paths["f16"].is_file():
            record.update(
                output_path=str(paths["f16"]),
                output_sha256=digest(paths["f16"]),
                output_bytes=paths["f16"].stat().st_size,
            )
        else:
            record["status"] = "failed"
        write_json(receipt, record)
        if record["status"] != "completed":
            raise RuntimeError("Shared CPU conversion failed; inspect its task-specific log")
    write_json(args.output / "stages/convert_f16.json", record)
    return registration, data, manifest, record


def inspect_imatrix(path):
    reader = gguf.GGUFReader(path)
    fields = {
        key: reader.get_field(key).contents() if reader.get_field(key) else None
        for key in ("general.type", "imatrix.chunk_count", "imatrix.chunk_size", "imatrix.datasets")
    }
    if (
        fields["general.type"] != "imatrix"
        or fields["imatrix.chunk_count"] != 32
        or fields["imatrix.chunk_size"] != 512
    ):
        raise ValueError(f"Native imatrix did not use exactly32x512 positions: {fields}")
    if not reader.tensors:
        raise ValueError("Native imatrix contains no tensors")
    return {
        "sha256": digest(path),
        "metadata": fields,
        "tensors": len(reader.tensors),
        "native_forward_positions": 16384,
        "exact_HF_calibration_ID_identity": False,
    }


@torch.inference_mode()
def evaluate_blocks(model, blocks):
    torch.cuda.synchronize()
    started = time.perf_counter()
    losses = []
    for row in blocks:
        logits = model(input_ids=row[None, :-1].to(model.device), use_cache=False).logits[0]
        losses.append(float(F.cross_entropy(logits.float(), row[1:].to(model.device))))
    torch.cuda.synchronize()
    nll = sum(losses) / len(losses)
    if not math.isfinite(nll):
        raise ValueError("Nonfinite common HF evaluation loss")
    return {
        "loss": nll,
        "perplexity": math.exp(nll),
        "block_losses": losses,
        "tokens": int(len(blocks) * (blocks.shape[1] - 1)),
        "seconds": time.perf_counter() - started,
        "input_tensor_sha256": tensor_hash(blocks[:, :-1]),
        "target_tensor_sha256": tensor_hash(blocks[:, 1:]),
    }


def prepare(args):
    if (args.output / "frozen_automatic.json").exists():
        raise FileExistsError("Automatic is already frozen; use test or audit")
    started = time.perf_counter()
    registration, data, manifest, conversion = convert(args)
    paths = native_paths(args)
    remaining = (
        sum(math.floor(W4_BYTES * ratio) for ratio in RATIOS if not paths[f"automatic_{ratio:.2f}"].exists())
        + 2 * 1024**3
    )
    if shutil.disk_usage(args.native_dir).free < remaining:
        raise RuntimeError("Not enough tmpfs space for the three new Automatic files and reserve")
    imatrix_stage = run_stage(
        args,
        "imatrix",
        [
            str(args.bin_dir / "llama-imatrix"),
            "-m",
            str(paths["f16"]),
            "-f",
            str(args.output / "calibration_native.txt"),
            "-o",
            str(paths["imatrix"]),
            "--output-format",
            "gguf",
            "-c",
            "512",
            "-t",
            "4",
            "-ngl",
            "99",
            "-b",
            "512",
            "-ub",
            "512",
            "--chunks",
            "32",
            "--no-ppl",
        ],
        paths["imatrix"],
    )
    imatrix = inspect_imatrix(paths["imatrix"])
    stages = {}
    for ratio in RATIOS:
        name = f"automatic_{ratio:.2f}"
        ceiling = math.floor(W4_BYTES * ratio)
        stages[name] = run_stage(
            args,
            name,
            [
                str(args.bin_dir / "llama-quantize"),
                "--imatrix",
                str(paths["imatrix"]),
                "--target-size",
                str(ceiling),
                "--state-file",
                str(paths["state"]),
                str(paths["f16"]),
                str(paths[name]),
                "F16",
                "4",
            ],
            paths[name],
        )
        if paths[name].stat().st_size > ceiling:
            raise ValueError(f"Official Automatic file exceeds preregistered ceiling {ceiling}")
    # No HF model coexists with the native GPU imatrix process.
    model, tokenizer, metadata = load_model(config_for(args.dataset))
    data, manifest = verify_prepared(args.data, tokenizer)
    if metadata["source_revision"] != REVISION or metadata["parameter_count"] != 6738415616:
        raise ValueError("Expected the original pinned Llama2 7B")
    fp16_validation = evaluate_blocks(model, data["validation"])
    fp16_bridge = apply_gguf(model, paths["f16"], require_fp16_identity=True)
    bridge_validation = evaluate_blocks(model, data["validation"])
    if bridge_validation["block_losses"] != fp16_validation["block_losses"]:
        raise ValueError("FP16 GGUF bridge did not preserve validation predictions exactly")
    variants = []
    for ratio in RATIOS:
        name, ceiling = f"automatic_{ratio:.2f}", math.floor(W4_BYTES * ratio)
        bridge_start = time.perf_counter()
        bridge = apply_gguf(model, paths[name])
        bridge_seconds = time.perf_counter() - bridge_start
        if bridge["tensor_payload_bytes"] > ceiling or bridge["file_size_bytes"] > ceiling:
            raise ValueError("Native Automatic payload/file budget violation")
        variants.append(
            {
                "method": "GGUF_Automatic",
                "budget_ratio": ratio,
                "byte_ceiling": ceiling,
                "bridge": bridge,
                "payload_bytes": bridge["tensor_payload_bytes"],
                "file_size_bytes": bridge["file_size_bytes"],
                "container_overhead_bytes": bridge["file_size_bytes"] - bridge["tensor_payload_bytes"],
                "validation": evaluate_blocks(model, data["validation"]),
                "bridge_seconds": bridge_seconds,
                "quantize_seconds": stages[name]["elapsed_seconds"],
            }
        )
    if (
        source_evidence(args) != registration["source"]
        or digest(args.data / "data_manifest.json") != registration["data_manifest_sha256"]
    ):
        raise ValueError("Sources or frozen data changed during Automatic preparation")
    frozen = {
        "status": "frozen_before_test",
        "dataset": args.dataset,
        "method": "GGUF_Automatic",
        "parameters": PARAMETERS,
        "model": metadata,
        "source": registration["source"],
        "preregistration_sha256": digest(args.output / "preregistration.json"),
        "data_manifest_sha256": registration["data_manifest_sha256"],
        "token_hashes": registration["token_hashes"],
        "calibration": registration["calibration"],
        "imatrix": imatrix,
        "state": {"path": str(paths["state"]), "sha256": digest(paths["state"])},
        "fp16_bridge": fp16_bridge,
        "fp16_validation": fp16_validation,
        "fp16_bridge_per_block_validation_identity": True,
        "variants": variants,
        "timings": {
            "conversion_seconds": conversion["elapsed_seconds"],
            "conversion_shared_between_corpora": True,
            "conversion_reused_in_this_invocation": conversion["shared_conversion_reused"],
            "shared_imatrix_seconds": imatrix_stage["elapsed_seconds"],
            "all_automatic_quantization_seconds": sum(row["elapsed_seconds"] for row in stages.values()),
            "preparation_wall_seconds": time.perf_counter() - started,
        },
        "timing_caveat": "One shared imatrix and one format-search state across three budgets; record shared and marginal costs separately. Conversion, bridge/hash checks, and evaluation are excluded from quantization time.",
        "budget_definition": "Official target-size constrains whole GGUF file; primary comparison reports actual native tensor payload. Container overhead makes the same numerical ceiling conservative for Automatic.",
        "evaluation_backend": "Native GGUF tensors dequantized to FP16 Linear and evaluated with common HF SDPA; native inference speed/VRAM not measured.",
        "test_access": "No test forward or loss in preparation; explicit separate test phase required.",
    }
    write_json(args.output / "frozen_automatic.json", frozen)
    print(
        json.dumps(
            {
                "status": frozen["status"],
                "dataset": args.dataset,
                "variants": [
                    {
                        "budget_ratio": row["budget_ratio"],
                        "payload_bytes": row["payload_bytes"],
                        "validation_loss": row["validation"]["loss"],
                    }
                    for row in variants
                ],
            }
        ),
        flush=True,
    )


def verify_frozen(args):
    frozen = json.loads((args.output / "frozen_automatic.json").read_text())
    if (
        frozen["status"] != "frozen_before_test"
        or frozen["dataset"] != args.dataset
        or frozen["parameters"] != PARAMETERS
    ):
        raise ValueError("Compatible completed Automatic freeze required")
    if frozen["source"] != source_evidence(args):
        raise ValueError("Official source, binary or adapter changed after freeze")
    if digest(args.data / "data_manifest.json") != frozen["data_manifest_sha256"]:
        raise ValueError("Frozen data manifest changed")
    if digest(args.output / "preregistration.json") != frozen["preregistration_sha256"]:
        raise ValueError("Automatic preregistration changed")
    paths = native_paths(args)
    if digest(args.output / "calibration_native.txt") != frozen["calibration"]["sha256"]:
        raise ValueError("Native calibration text changed")
    if (
        inspect_imatrix(paths["imatrix"]) != frozen["imatrix"]
        or digest(paths["state"]) != frozen["state"]["sha256"]
    ):
        raise ValueError("Frozen native imatrix or format-search state changed")
    if [row["budget_ratio"] for row in frozen["variants"]] != list(RATIOS):
        raise ValueError("Frozen budget coverage differs")
    records = [frozen["fp16_bridge"]] + [row["bridge"] for row in frozen["variants"]]
    for row in records:
        path = Path(row["model_path"])
        allowed = path == paths["f16"] or path.parent == args.native_dir
        if not allowed or path.stat().st_size != row["file_size_bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Frozen native model changed: {path}")
    for row in frozen["variants"]:
        ceiling = math.floor(W4_BYTES * row["budget_ratio"])
        if row["byte_ceiling"] != ceiling or not row["payload_bytes"] <= row["file_size_bytes"] <= ceiling:
            raise ValueError("Frozen Automatic budget mismatch")
    return frozen


def test(args):
    if (args.output / "test_results.json").exists():
        raise FileExistsError("Preserving the existing frozen-baseline test measurement")
    if args.experiment_freeze is None:
        raise ValueError("--experiment-freeze is required before any test forward")
    overall = json.loads(args.experiment_freeze.read_text())
    if (
        overall.get("status") != "frozen_before_test"
        or overall.get("dataset") != args.dataset
        or overall.get("data_manifest_sha256") != digest(args.data / "data_manifest.json")
        or not overall.get("selections")
    ):
        raise ValueError("The competing experiment selections must be frozen first")
    for name, value in overall.get("source_hashes", {}).items():
        if digest(ROOT / name) != value:
            raise ValueError("A competing experiment source changed after freeze")
    for row in overall["selections"]:
        if digest(ROOT / row["selection_file"]) != row["selection_sha256"]:
            raise ValueError("A competing selected configuration changed after freeze")
    frozen = verify_frozen(args)
    model, tokenizer, metadata = load_model(config_for(args.dataset))
    if model_identity(metadata) != model_identity(frozen["model"]):
        raise ValueError("Original HF model identity changed after freeze")
    data, manifest = verify_prepared(args.data, tokenizer)
    if any(tensor_hash(data[split]) != value for split, value in frozen["token_hashes"].items()):
        raise ValueError("Exact frozen token tensors changed")
    apply_gguf(model, native_paths(args)["f16"], require_fp16_identity=True)
    fp16_test = evaluate_blocks(model, data["test"])
    variants = []
    for row in frozen["variants"]:
        bridge = apply_gguf(model, row["bridge"]["model_path"])
        if bridge != row["bridge"]:
            raise ValueError("Native tensor bridge evidence changed after freeze")
        validation = evaluate_blocks(model, data["validation"])
        if validation["block_losses"] != row["validation"]["block_losses"]:
            raise ValueError("Frozen Automatic validation predictions changed before test")
        variants.append(
            {
                "method": "GGUF_Automatic",
                "budget_ratio": row["budget_ratio"],
                "payload_bytes": row["payload_bytes"],
                "file_size_bytes": row["file_size_bytes"],
                "validation": validation,
                "test": evaluate_blocks(model, data["test"]),
                "quantize_seconds": row["quantize_seconds"],
                "bridge": bridge,
            }
        )
    result = {
        "status": "completed",
        "dataset": args.dataset,
        "method": "GGUF_Automatic",
        "frozen_automatic_sha256": digest(args.output / "frozen_automatic.json"),
        "experiment_freeze_path": str(args.experiment_freeze),
        "experiment_freeze_sha256": digest(args.experiment_freeze),
        "data_manifest_sha256": frozen["data_manifest_sha256"],
        "fp16_test": fp16_test,
        "variants": variants,
        "timings": frozen["timings"],
        "calibration_caveat": CALIBRATION_CAVEAT,
        "evaluation_backend": frozen["evaluation_backend"],
    }
    write_json(args.output / "test_results.json", result)
    print(
        json.dumps(
            {
                "status": "completed",
                "dataset": args.dataset,
                "test_perplexities": {
                    str(row["budget_ratio"]): row["test"]["perplexity"] for row in variants
                },
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["wikitext2", "pg19"], default="wikitext2")
    parser.add_argument("--phase", choices=["convert", "prepare", "test", "audit"], default="prepare")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--shared-f16", type=Path, default=Path("/dev/shm/ca-mpq-v2/llama_shared/fp16.gguf"))
    parser.add_argument("--bin-dir", type=Path, default=AUTHOR / "build-cuda/bin")
    parser.add_argument("--experiment-freeze", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=7200)
    args = parser.parse_args()
    args.data = (args.data or ROOT / "data/ca_mpq_v2" / args.dataset).resolve()
    args.output = (args.output or ROOT / "results/ca_mpq_v2" / args.dataset / "automatic").resolve()
    args.native_dir = (args.native_dir or Path("/dev/shm/ca-mpq-v2-automatic") / args.dataset).resolve()
    args.bin_dir = args.bin_dir.resolve()
    args.shared_f16 = args.shared_f16.resolve()
    if not args.native_dir.is_relative_to(Path("/dev/shm")) or args.native_dir == Path("/dev/shm"):
        raise ValueError("Native GGUF files must use a task-specific subdirectory of /dev/shm")
    if not args.shared_f16.is_relative_to(Path("/dev/shm")) or args.shared_f16.parent == Path("/dev/shm"):
        raise ValueError("The shared FP16 GGUF must use a task-specific subdirectory of /dev/shm")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        raise ValueError("Positive finite timeout required")
    if args.phase in ("prepare", "test"):
        if (
            os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1")
            or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1
        ):
            raise RuntimeError("An explicitly scheduled single physical GPU0 orGPU1 is required")
    torch.set_num_threads(4)
    torch.manual_seed(PARAMETERS["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    args.native_dir.mkdir(parents=True, exist_ok=True)
    args.shared_f16.parent.mkdir(parents=True, exist_ok=True)
    for subdir in ("raw", "stages"):
        (args.output / subdir).mkdir(exist_ok=True)
    try:
        if args.phase == "convert":
            convert(args)
        elif args.phase == "prepare":
            prepare(args)
        elif args.phase == "test":
            test(args)
        else:
            frozen = verify_frozen(args)
            audit_result = {
                "status": "passed",
                "dataset": args.dataset,
                "native_models_verified": 4,
                "budget_variants": len(frozen["variants"]),
                "test_forward_used": False,
                "frozen_automatic_sha256": digest(args.output / "frozen_automatic.json"),
            }
            write_json(args.output / "audit.json", audit_result)
            print(json.dumps(audit_result))
    except Exception as error:
        write_json(
            args.output / "status.json",
            {"status": "failed", "phase": args.phase, "error": repr(error)},
        )
        raise


if __name__ == "__main__":
    main()
