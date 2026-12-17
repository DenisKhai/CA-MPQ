#!/usr/bin/env python3
"""Run actual GGUF quantization and measurements; never synthesize metrics.

Only the Python standard library is required by this orchestrator. The external
HF converter requires the dependencies of the selected llama.cpp checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import threading
import time


def parse_perplexity(text: str) -> dict:
    """Accept only the final aggregate, never a partial progress estimate."""
    number = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    matches = list(
        re.finditer(
            rf"Final estimate:\s*PPL\s*=\s*({number})" rf"(?:\s*(?:\+/-|±)\s*({number}))?", text, re.I
        )
    )
    if not matches:
        raise ValueError("No final llama-perplexity estimate found in raw output")
    match = matches[-1]
    value = float(match.group(1))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid final perplexity")
    uncertainty = float(match.group(2)) if match.group(2) else None
    if uncertainty is not None and not math.isfinite(uncertainty):
        raise ValueError("Invalid perplexity uncertainty")
    return {
        "perplexity": value,
        "nll_from_reported_ppl": math.log(value),
        "reported_uncertainty": uncertainty,
        "precision_note": "NLL is reconstructed from the rounded CLI PPL",
    }


def parse_bench_json(text: str) -> list[dict]:
    """Read llama-bench's JSON array, tolerating diagnostic prefix lines."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", text):
        try:
            rows, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if not isinstance(rows, list) or not rows:
            continue
        if not all(isinstance(row, dict) and "avg_ts" in row for row in rows):
            continue
        for row in rows:
            row.pop("test_time", None)
            value = row["avg_ts"]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("llama-bench avg_ts is not numeric")
            if not math.isfinite(value) or value <= 0:
                raise ValueError("llama-bench avg_ts is not positive and finite")
        return rows
    raise ValueError("No valid llama-bench JSON result array found")


def supports_flag(help_text: str, flag: str) -> bool:
    return bool(re.search(r"(?<![\w-])" + re.escape(flag) + r"(?=[\s,=<\[]|$)", help_text))


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--llama-dir", required=True, type=Path, help="llama.cpp source checkout")
    p.add_argument("--bin-dir", type=Path, help="default: LLAMA_DIR/build/bin")
    p.add_argument(
        "--hf-model", required=True, type=Path, help="Local ORIGINAL unquantized Hugging Face model directory"
    )
    p.add_argument("--calibration-file", required=True, type=Path)
    p.add_argument(
        "--validation-file",
        type=Path,
        help="Optional disjoint validation corpus for configuration selection; test is reporting only",
    )
    p.add_argument("--test-file", required=True, type=Path)
    p.add_argument(
        "--quality-tolerance-nll",
        type=float,
        default=0.1,
        help="Maximum validation NLL increase relative to native FP16 (default: 0.1 nat/token)",
    )
    p.add_argument(
        "--hf-evaluation-config",
        type=Path,
        help="Optional HF evaluation config; runs the GGUF bridge before completion or cleanup",
    )
    p.add_argument(
        "--hf-evaluation-data-dir",
        type=Path,
        help="Prepared token directory for the optional HF-equivalent GGUF evaluation",
    )
    p.add_argument(
        "--hf-device",
        help="Bridge device override, e.g. cuda:0 when CUDA_VISIBLE_DEVICES selects one physical GPU",
    )
    p.add_argument(
        "--verify-packed-exports",
        action="store_true",
        help="Also reload and verify the completed Python run's packed exports in the HF bridge",
    )
    p.add_argument("--output", required=True, type=Path, help="New output directory")
    p.add_argument(
        "--f16-path",
        type=Path,
        help="New F16 GGUF path, optionally on a separate filesystem; default: OUTPUT/model-f16.gguf",
    )
    p.add_argument(
        "--remove-gguf-after",
        action="store_true",
        help="After all measurements complete, record hashes and delete this run's FP16/Q4/automatic GGUF files",
    )
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--target-size", help="llama.cpp size string, e.g. 650m or 1.5g")
    budget.add_argument("--target-bpw", type=float)
    p.add_argument("--python", default=sys.executable, help="Python for HF->GGUF converter")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--gpu-layers", type=int, default=0)
    p.add_argument("--ctx-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--ubatch-size", type=int, default=128)
    p.add_argument("--ppl-chunks", type=int, default=-1)
    p.add_argument("--bench-prompt", type=int, default=128)
    p.add_argument("--bench-gen", type=int, default=32)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument(
        "--timeout-seconds",
        type=float,
        default=3600,
        help="Timeout for EACH external stage, not total runtime",
    )
    p.add_argument("--help-timeout-seconds", type=float, default=30)
    p.add_argument(
        "--max-log-mib", type=int, default=8, help="Maximum saved bytes per stdout/stderr stream, in MiB"
    )
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=1,
        help="Disk reserve before stages; estimated artifact space is checked separately",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print commands without requiring any external tools/files"
    )
    return p


def validate_options(args: argparse.Namespace) -> None:
    for name in (
        "threads",
        "ctx_size",
        "batch_size",
        "ubatch_size",
        "bench_prompt",
        "bench_gen",
        "repetitions",
        "timeout_seconds",
        "help_timeout_seconds",
        "max_log_mib",
        "min_free_gib",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive and finite")
    if args.ppl_chunks != -1 and args.ppl_chunks < 1:
        raise ValueError("--ppl-chunks must be -1 or a positive integer")
    if not math.isfinite(args.quality_tolerance_nll) or args.quality_tolerance_nll < 0:
        raise ValueError("--quality-tolerance-nll must be nonnegative and finite")
    if (args.hf_evaluation_config is None) != (args.hf_evaluation_data_dir is None):
        raise ValueError("--hf-evaluation-config and --hf-evaluation-data-dir must be supplied together")
    if args.hf_device is not None and args.hf_evaluation_config is None:
        raise ValueError("--hf-device requires --hf-evaluation-config")
    if args.verify_packed_exports and args.hf_evaluation_config is None:
        raise ValueError("--verify-packed-exports requires --hf-evaluation-config")
    if args.target_bpw is not None and (not math.isfinite(args.target_bpw) or not 0 < args.target_bpw <= 16):
        raise ValueError("--target-bpw must be finite and in (0, 16]")
    if args.target_size is not None and not re.fullmatch(r"\d+(?:\.\d+)?[kKmMgG]?", args.target_size):
        raise ValueError("--target-size must be a positive numeric size, optionally suffixed k/m/g")
    if args.target_size is not None and float(args.target_size.rstrip("kKmMgG")) <= 0:
        raise ValueError("--target-size must be positive")


def build_commands(args: argparse.Namespace, baseline_bytes: int | None = None) -> list[dict]:
    """All commands are argument arrays. Paths and user strings are never shell code."""
    root = args.llama_dir.resolve()
    bindir = (args.bin_dir or root / "build/bin").resolve()
    out = args.output.resolve()
    f16 = (args.f16_path or out / "model-f16.gguf").resolve()
    q4, auto = (out / name for name in ("model-Q4_K_M.gguf", "model-auto.gguf"))
    imatrix = out / "imatrix.gguf"
    common = [
        "-t",
        str(args.threads),
        "-ngl",
        str(args.gpu_layers),
        "-b",
        str(args.batch_size),
        "-ub",
        str(args.ubatch_size),
    ]
    target_flag = "--target-bpw" if args.target_bpw is not None else "--target-size"
    target_value = (
        str(args.target_bpw)
        if args.target_bpw is not None
        else args.target_size
        if args.target_size is not None
        else str(baseline_bytes)
        if baseline_bytes is not None
        else "<Q4_K_M_FILE_BYTES>"
    )
    stages = [
        {
            "stage": "convert",
            "argv": [
                args.python,
                str(root / "convert_hf_to_gguf.py"),
                str(args.hf_model.resolve()),
                "--outfile",
                str(f16),
                "--outtype",
                "f16",
            ],
            "artifact": str(f16),
        },
        {
            "stage": "imatrix",
            "argv": [
                str(bindir / "llama-imatrix"),
                "-m",
                str(f16),
                "-f",
                str(args.calibration_file.resolve()),
                "-o",
                str(imatrix),
                "--output-format",
                "gguf",
                "-c",
                str(args.ctx_size),
                *common,
            ],
            "artifact": str(imatrix),
        },
        {
            "stage": "quantize_Q4_K_M",
            "argv": [
                str(bindir / "llama-quantize"),
                "--imatrix",
                str(imatrix),
                str(f16),
                str(q4),
                "Q4_K_M",
                str(args.threads),
            ],
            "artifact": str(q4),
        },
    ]
    for label, model in (("FP16", f16), ("Q4_K_M", q4), ("automatic", auto)):
        if label == "automatic":
            stages.append(
                {
                    "stage": "quantize_auto",
                    "argv": [
                        str(bindir / "llama-quantize"),
                        "--imatrix",
                        str(imatrix),
                        target_flag,
                        target_value,
                        "--state-file",
                        str(out / "auto.bpw_state"),
                        str(f16),
                        str(auto),
                        "F16",
                        str(args.threads),
                    ],
                    "artifact": str(auto),
                }
            )
        if args.validation_file is not None:
            stages.append(
                {
                    "stage": "validation_perplexity_" + label,
                    "variant": label,
                    "argv": [
                        str(bindir / "llama-perplexity"),
                        "-m",
                        str(model),
                        "-f",
                        str(args.validation_file.resolve()),
                        "-c",
                        str(args.ctx_size),
                        "--chunks",
                        str(args.ppl_chunks),
                        *common,
                    ],
                }
            )
        stages.append(
            {
                "stage": "perplexity_" + label,
                "variant": label,
                "argv": [
                    str(bindir / "llama-perplexity"),
                    "-m",
                    str(model),
                    "-f",
                    str(args.test_file.resolve()),
                    "-c",
                    str(args.ctx_size),
                    "--chunks",
                    str(args.ppl_chunks),
                    *common,
                ],
            }
        )
        stages.append(
            {
                "stage": "bench_" + label,
                "variant": label,
                "argv": [
                    str(bindir / "llama-bench"),
                    "-m",
                    str(model),
                    "-p",
                    str(args.bench_prompt),
                    "-n",
                    str(args.bench_gen),
                    "-r",
                    str(args.repetitions),
                    "-o",
                    "json",
                    *common,
                ],
            }
        )
    if args.hf_evaluation_config is not None:
        output = out / "hf_equivalent.json"
        command = [
            sys.executable,
            str(Path(__file__).with_name("evaluate_gguf_hf.py").resolve()),
            "--config",
            str(args.hf_evaluation_config.resolve()),
            "--data-dir",
            str(args.hf_evaluation_data_dir.resolve()),
            "--gguf",
            f"FP16={f16}",
            "--gguf",
            f"Q4_K_M={q4}",
            "--gguf",
            f"automatic={auto}",
            "--output",
            str(output),
        ]
        bridge_budget = (
            target_size_bytes(args.target_size)
            if args.target_size is not None
            else baseline_bytes
            if args.target_bpw is None
            else None
        )
        if bridge_budget is not None:
            command.extend(["--budget-bytes", str(bridge_budget)])
        if args.hf_device is not None:
            command.extend(["--device", args.hf_device])
        if args.verify_packed_exports:
            command.append("--verify-packed-exports")
        stages.append({"stage": "hf_equivalent", "argv": command, "artifact": str(output)})
    return stages


def run_command(argv: list[str], prefix: Path, timeout: float, max_log_bytes: int = 8 * 1024**2) -> dict:
    stdout_path, stderr_path = Path(str(prefix) + ".stdout.txt"), Path(str(prefix) + ".stderr.txt")
    record = {"argv": argv, "stdout": str(stdout_path), "stderr": str(stderr_path)}
    start = time.monotonic()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:

        def drain(pipe, destination, name):
            total = 0
            while True:
                # read() can wait for 64 KiB or EOF; read1() returns available
                # output so a long-running stage's progress stays observable.
                block = pipe.read1(65536)
                if not block:
                    break
                if total < max_log_bytes:
                    destination.write(block[: max_log_bytes - total])
                    destination.flush()
                total += len(block)
            pipe.close()
            record[name + "_bytes_seen"] = total
            record[name + "_truncated"] = total > max_log_bytes

        try:
            process = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
            )
            readers = [
                threading.Thread(target=drain, args=(process.stdout, stdout, "stdout")),
                threading.Thread(target=drain, args=(process.stderr, stderr, "stderr")),
            ]
            for reader in readers:
                reader.start()
            try:
                record["returncode"] = process.wait(timeout=timeout)
                record["status"] = "completed" if process.returncode == 0 else "failed"
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                record.update(
                    status="timeout", returncode=process.returncode, error=f"Exceeded {timeout:g} seconds"
                )
            finally:
                for reader in readers:
                    reader.join()
        except OSError as exc:
            record.update(status="failed", returncode=None, error=str(exc))
    record["elapsed_seconds"] = time.monotonic() - start
    return record


def read_output(record: dict) -> str:
    return "\n".join(Path(record[key]).read_text(errors="replace") for key in ("stdout", "stderr"))


def write_json(path: Path, data: dict | list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_inputs(args: argparse.Namespace) -> dict:
    model = args.hf_model.resolve()
    if not (model / "config.json").is_file():
        raise ValueError("--hf-model must contain the original Hugging Face config.json")
    config = json.loads((model / "config.json").read_text())
    if config.get("quantization_config"):
        raise ValueError("The source model declares quantization_config; use original floating-point weights")
    if not list(model.glob("*.safetensors")) and not list(model.glob("pytorch_model*.bin")):
        raise ValueError(
            "No original HF weights found; GGUF input is not accepted by this converter workflow"
        )
    files = {}
    corpus_keys = ["calibration_file", "test_file"]
    if args.validation_file is not None:
        corpus_keys.append("validation_file")
    seen_corpora = {}
    for key in corpus_keys:
        path = getattr(args, key).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{key} must be a non-empty UTF-8 corpus file: {path}")
        # Reject malformed text without retaining the corpus in the output.
        with path.open(encoding="utf-8") as handle:
            for _ in handle:
                pass
        files[key] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}
        previous = seen_corpora.get(files[key]["sha256"])
        if previous is not None:
            raise ValueError(f"{previous} and {key} are identical; use disjoint source documents")
        seen_corpora[files[key]["sha256"]] = key
    files["source_model"] = {
        "path": str(model),
        "config_sha256": digest(model / "config.json"),
        "weights_must_be_original_fp": True,
    }
    if args.hf_evaluation_config is not None:
        if not args.hf_evaluation_config.is_file() or not args.hf_evaluation_data_dir.is_dir():
            raise ValueError("HF evaluation requires an existing config file and prepared data directory")
        files["hf_evaluation"] = {
            "config_path": str(args.hf_evaluation_config.resolve()),
            "config_sha256": digest(args.hf_evaluation_config),
            "data_dir": str(args.hf_evaluation_data_dir.resolve()),
        }
    return files


def store_perplexity_result(row: dict, stage: dict, record: dict) -> None:
    """Keep the original test fields and separate every validation statistic."""
    prefix = "validation_" if stage["stage"].startswith("validation_perplexity_") else ""
    row.update({prefix + key: value for key, value in parse_perplexity(read_output(record)).items()})
    model = Path(stage["argv"][stage["argv"].index("-m") + 1])
    row.update(model_path=str(model), file_size_bytes=model.stat().st_size)
    row[prefix + "perplexity_elapsed_seconds"] = record["elapsed_seconds"]


def target_size_bytes(value: str) -> int:
    """Interpret the size suffix subset accepted by this runner, using KiB units."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([kKmMgG]?)", value)
    if match is None:
        raise ValueError("Invalid target size")
    exponent = {"": 0, "k": 1, "m": 2, "g": 3}[match.group(2).lower()]
    return int(float(match.group(1)) * 1024**exponent)


def summarize_selection(args: argparse.Namespace, variants: dict) -> dict:
    """Select only from measured variants using validation, never test scores.

    Quality and size constraints are separate experiments. A variant exceeding
    the size budget may still be the minimum feasible quality-constrained model.
    No search between the measured formats or native runs is implied.
    """
    budget = (
        target_size_bytes(args.target_size)
        if args.target_size is not None
        else None
        if args.target_bpw is not None
        else variants["Q4_K_M"]["file_size_bytes"]
    )
    rows = []
    for method, variant in variants.items():
        rows.append(
            {
                "method": method,
                "size_bytes": variant["file_size_bytes"],
                "within_size_budget": variant["file_size_bytes"] <= budget if budget is not None else None,
                "validation_loss": variant.get("validation_nll_from_reported_ppl"),
                "validation_perplexity": variant.get("validation_perplexity"),
                "test_loss": variant["nll_from_reported_ppl"],
                "test_perplexity": variant["perplexity"],
                "llama_bench": variant.get("llama_bench"),
            }
        )
    scope = "minimum among measured native GGUF variants in this run; not a global optimum or cross-backend comparison"
    quality = {
        "status": "not_run_without_validation",
        "reference": "FP16",
        "maximum_nll_increase": args.quality_tolerance_nll,
        "selected": None,
        "per_method": {},
        "candidates": rows,
        "scope": scope,
        "selection_split": "validation",
        "test_used_for_selection": False,
    }
    size = {
        "budget_bytes": budget,
        "budget_basis": "actual GGUF file bytes",
        "target_bpw": args.target_bpw,
        "selected": None,
        "candidates": rows,
        "selection_split": "validation",
        "test_used_for_selection": False,
        "status": "not_run_without_validation" if budget is not None else "unavailable_for_bpw_target",
        "scope": scope,
    }
    if args.validation_file is None:
        return {"quality_constrained": quality, "size_constrained": size}
    reference = variants["FP16"]["validation_nll_from_reported_ppl"]
    for row in rows:
        value = row["validation_loss"]
        if value is None or not math.isfinite(value):
            raise ValueError("All variants require finite validation NLL before selection")
        row["validation_nll_increase"] = value - reference
        row["within_quality_tolerance"] = value <= reference + args.quality_tolerance_nll
        quality["per_method"][row["method"]] = {
            "status": "feasible"
            if row["within_quality_tolerance"]
            else "no_measured_variant_within_tolerance",
            "measured_configurations": 1,
            "selected": dict(row) if row["within_quality_tolerance"] else None,
        }
    eligible = [row for row in rows if row["within_quality_tolerance"]]
    quality.update(
        status="completed",
        reference_validation_loss=reference,
        selected=min(eligible, key=lambda row: (row["size_bytes"], row["method"])) if eligible else None,
    )
    if budget is not None:
        eligible = [row for row in rows if row["within_size_budget"]]
        size.update(
            status="completed",
            selected=min(eligible, key=lambda row: (row["validation_loss"], row["method"]))
            if eligible
            else None,
        )
    return {"quality_constrained": quality, "size_constrained": size}


def preflight(args: argparse.Namespace, result: dict, raw: Path) -> None:
    root = args.llama_dir.resolve()
    bindir = (args.bin_dir or root / "build/bin").resolve()
    converter = root / "convert_hf_to_gguf.py"
    checks = [
        ("converter", [args.python, str(converter), "--help"], ["--outfile", "--outtype"]),
        (
            "imatrix",
            [str(bindir / "llama-imatrix"), "--help"],
            ["-m", "-f", "-o", "--output-format", "-c", "-t", "-ngl", "-b", "-ub"],
        ),
        (
            "quantize",
            [str(bindir / "llama-quantize"), "--help"],
            ["--imatrix", "--state-file", "--target-bpw" if args.target_bpw is not None else "--target-size"],
        ),
        (
            "perplexity",
            [str(bindir / "llama-perplexity"), "--help"],
            ["-m", "-f", "-c", "--chunks", "-t", "-ngl", "-b", "-ub"],
        ),
        (
            "bench",
            [str(bindir / "llama-bench"), "--help"],
            ["-m", "-p", "-n", "-r", "-o", "-t", "-ngl", "-b", "-ub"],
        ),
    ]
    for name, argv, flags in checks:
        record = run_command(
            argv, raw / ("help_" + name), args.help_timeout_seconds, args.max_log_mib * 1024**2
        )
        text = read_output(record)
        missing = [flag for flag in flags if not supports_flag(text, flag)]
        record.update(tool=name, missing_flags=missing)
        result["preflight"].append(record)
        # Some CLI versions return 1 for --help; recognize documented syntax.
        if missing or record["status"] == "timeout" or record.get("error"):
            raise ValueError(f"{name} preflight failed; missing flags={missing}; inspect {record['stderr']}")
    commit = run_command(["git", "-C", str(root), "rev-parse", "HEAD"], raw / "source_commit", 10)
    result["llama_cpp_commit"] = (
        Path(commit["stdout"]).read_text().strip() if commit["status"] == "completed" else None
    )
    result["source_commit_probe"] = commit


def remove_generated_models(args: argparse.Namespace, result: dict, output_json: Path) -> None:
    """Remove only this completed run's three models after persisting provenance."""
    if result.get("status") != "completed":
        raise ValueError("Generated models may only be removed after all measurements complete")
    out, source = args.output.resolve(), args.hf_model.resolve()
    expected = {
        "FP16": (args.f16_path or out / "model-f16.gguf").resolve(),
        "Q4_K_M": out / "model-Q4_K_M.gguf",
        "automatic": out / "model-auto.gguf",
    }
    artifacts = []
    for variant, expected_path in expected.items():
        row = result["variants"][variant]
        path = Path(row["model_path"])
        if path.is_symlink() or path.resolve() != expected_path:
            raise ValueError(f"Refusing cleanup of unexpected model path for {variant}: {path}")
        if path.resolve().is_relative_to(source):
            raise ValueError(f"Refusing cleanup inside the source Hugging Face model directory: {path}")
        if not path.is_file() or path.stat().st_size != row["file_size_bytes"]:
            raise ValueError(f"Generated model is missing or changed size before cleanup: {path}")
        sha256 = digest(path)
        artifacts.append(
            {
                "variant": variant,
                "path": str(path.resolve()),
                "file_size_bytes": row["file_size_bytes"],
                "sha256": sha256,
                "removed": False,
            }
        )
    # Persist all evidence before deleting even the first file.
    result["cleanup"] = {"requested": True, "status": "running", "artifacts": artifacts, "removed_paths": []}
    for artifact in artifacts:
        result["variants"][artifact["variant"]]["model_sha256"] = artifact["sha256"]
    write_json(output_json, result)
    for artifact in artifacts:
        Path(artifact["path"]).unlink()
        artifact["removed"] = True
        result["cleanup"]["removed_paths"].append(artifact["path"])
        result["variants"][artifact["variant"]]["model_removed"] = True
        write_json(output_json, result)
    result["cleanup"]["status"] = "completed"
    write_json(output_json, result)


def execute(args: argparse.Namespace) -> int:
    validate_options(args)
    commands = build_commands(args)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run",
                    "executed": False,
                    "note": "External tools, files and flags have not been validated; no metrics measured.",
                    "remove_generated_gguf_after_completion": args.remove_gguf_after,
                    "default_target": "exact Q4_K_M GGUF byte size, resolved after baseline quantization",
                    "commands": commands,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    out = args.output.resolve()
    f16 = Path(commands[0]["artifact"])
    if f16.exists():
        raise ValueError(f"F16 output already exists; choose a fresh --f16-path: {f16}")
    if f16 in {out / "model-Q4_K_M.gguf", out / "model-auto.gguf", out / "imatrix.gguf"}:
        raise ValueError("--f16-path must be distinct from quantized models and imatrix")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory is not empty; choose a fresh --output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"
    raw.mkdir()
    result = {
        "status": "running",
        "measurement_kind": "real_llama_cpp",
        "preflight": [],
        "stages": [],
        "variants": {},
        "cleanup": {
            "requested": args.remove_gguf_after,
            "status": "pending" if args.remove_gguf_after else "not_requested",
        },
        "settings": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        "environment": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "protocol": {
            "name": "llama-perplexity-native",
            "within_run_comparable": True,
            "comparable_to_huggingface_results": False,
            "reason": "Different token windows, BOS/masking/aggregation may change PPL; align and verify before cross-backend comparison.",
            "calibration_test_document_disjointness": "must be established by dataset preparation; file hashes alone do not prove it",
            "validation_document_disjointness": "when supplied, validation must also use disjoint documents; matching file hashes are rejected",
            "configuration_selection": "validation only; test PPL is reporting only",
            "benchmark": "llama-bench synthetic pp/tg; excludes tokenization and sampling",
            "vram": "not measured by this script; file bytes are not VRAM",
        },
    }
    output_json = out / "results.json"
    try:
        result["inputs"] = validate_inputs(args)
        preflight(args, result, raw)
        f16.parent.mkdir(parents=True, exist_ok=True)
        write_json(output_json, result)
        for index in range(len(commands)):
            # Default auto budget is the actual baseline file size, not nominal 4 bits.
            if (
                commands[index]["stage"] == "quantize_auto"
                and args.target_size is None
                and args.target_bpw is None
            ):
                commands = build_commands(args, (out / "model-Q4_K_M.gguf").stat().st_size)
            stage = commands[index]
            artifact_filesystem = Path(stage["artifact"]).parent if "artifact" in stage else out
            free = shutil.disk_usage(artifact_filesystem).free
            required = 0
            if stage["stage"] == "convert":
                model = args.hf_model.resolve()
                weights = list(model.glob("*.safetensors")) or list(model.glob("pytorch_model*.bin"))
                required = int(sum(p.stat().st_size for p in weights) * 1.05)
            elif stage["stage"] == "quantize_Q4_K_M":
                required = int(f16.stat().st_size * 0.35)
            elif stage["stage"] == "quantize_auto":
                # Conservative allowance; not a promise of the eventual model size.
                if args.target_bpw is not None:
                    required = int(f16.stat().st_size * (args.target_bpw / 16 + 0.05))
                elif args.target_size is not None:
                    required = int(target_size_bytes(args.target_size) * 1.05)
                else:
                    required = int((out / "model-Q4_K_M.gguf").stat().st_size * 1.05)
            result["disk_check"] = {
                "stage": stage["stage"],
                "free_bytes": free,
                "filesystem_path": str(artifact_filesystem),
                "estimated_artifact_bytes": required,
                "reserve_bytes": int(args.min_free_gib * 1024**3),
            }
            if free < required + args.min_free_gib * 1024**3:
                raise RuntimeError(
                    f"Insufficient free disk before {stage['stage']}: free={free} bytes, "
                    f"estimated artifact={required} bytes plus reserve; existing artifacts preserved"
                )
            print(f"[{index + 1}/{len(commands)}] {stage['stage']}", flush=True)
            record = run_command(
                stage["argv"], raw / stage["stage"], args.timeout_seconds, args.max_log_mib * 1024**2
            )
            record["stage"] = stage["stage"]
            result["stages"].append(record)
            write_json(output_json, result)
            if record["status"] != "completed":
                raise RuntimeError(f"{stage['stage']}: {record['status']}; see raw output")
            if "artifact" in stage:
                artifact = Path(stage["artifact"])
                if not artifact.is_file() or artifact.stat().st_size <= 0:
                    raise RuntimeError(f"{stage['stage']} produced no non-empty artifact")
                record["artifact_bytes"] = artifact.stat().st_size
            if stage["stage"].startswith(("perplexity_", "validation_perplexity_")):
                row = result["variants"].setdefault(stage["variant"], {})
                store_perplexity_result(row, stage, record)
            if stage["stage"].startswith("bench_"):
                row = result["variants"].setdefault(stage["variant"], {})
                stdout = Path(record["stdout"])
                row["llama_bench"] = parse_bench_json(stdout.read_text(errors="replace"))
                write_json(stdout, row["llama_bench"])
                row["bench_elapsed_seconds"] = record["elapsed_seconds"]
            if stage["stage"] == "hf_equivalent":
                bridge_path = Path(stage["artifact"])
                bridge = json.loads(bridge_path.read_text())
                if bridge.get("status") != "completed":
                    raise RuntimeError(
                        "HF-equivalent GGUF evaluation did not complete successfully; all GGUF files preserved"
                    )
                result["hf_equivalent"] = {
                    "status": "completed",
                    "path": str(bridge_path),
                    "sha256": digest(bridge_path),
                }
            write_json(output_json, result)
        baseline = result["variants"]["Q4_K_M"]["file_size_bytes"]
        automatic = result["variants"]["automatic"]["file_size_bytes"]
        result["size_comparison"] = {
            "automatic_minus_baseline_bytes": automatic - baseline,
            "automatic_to_baseline_ratio": automatic / baseline,
            "equal_size_claim": automatic == baseline,
            "note": "Discrete tensor formats may prevent an exact size match; use measured sizes.",
        }
        result.update(summarize_selection(args, result["variants"]))
        result["status"] = "completed"
    except (OSError, ValueError, RuntimeError) as exc:
        result["status"] = "failed"
        result["error"] = str(exc)
        print(str(exc), file=sys.stderr)
    finally:
        write_json(output_json, result)
    if result["status"] != "completed" and args.remove_gguf_after:
        result["cleanup"]["status"] = "skipped_incomplete_measurements"
        write_json(output_json, result)
    if result["status"] == "completed" and args.remove_gguf_after:
        try:
            remove_generated_models(args, result, output_json)
        except (OSError, ValueError, KeyError) as exc:
            result["cleanup"].update(status="failed", error=str(exc))
            write_json(output_json, result)
            print(f"Measurements completed, but GGUF cleanup failed: {exc}", file=sys.stderr)
    print(str(output_json), flush=True)
    return 0 if result["status"] == "completed" and result["cleanup"]["status"] != "failed" else 1


def main(argv: list[str] | None = None) -> int:
    try:
        return execute(parser().parse_args(argv))
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
