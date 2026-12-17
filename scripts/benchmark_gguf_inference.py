#!/usr/bin/env python3
"""Time the frozen PG-19 GGUF variants on GPU 0 and GPU 1, one at a time."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
CPP = Path(__file__).with_suffix(".cpp").resolve()
LLAMA = ROOT / "vendor/llama.cpp"
LIB = LLAMA / "build-cuda/bin"
BASE = ROOT / "results/ca_mpq_v2"
DATA = ROOT / "data/ca_mpq_v2/pg19"
FREEZE = BASE / "pg19/automatic/frozen_automatic.json"
TARGET = BASE / "inference/gguf.json"
WARMUP = [7, 8]
MEASURE = list(range(7))


def sha(path):
    alg = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            alg.update(chunk)
    return alg.hexdigest()


def prompts(frozen):
    manifest = DATA / "data_manifest.json"
    tensor_path = DATA / "validation.pt"
    if sha(manifest) != frozen["data_manifest_sha256"]:
        raise ValueError("PG-19 data manifest changed")
    meta = json.loads(manifest.read_text())["splits"]["validation"]
    if sha(tensor_path) != meta["artifact_sha256"]:
        raise ValueError("PG-19 validation file changed")
    tokens = torch.load(tensor_path, map_location="cpu", weights_only=True)
    if (
        tokens.dtype != torch.long
        or tuple(tokens.shape) != (16, 513)
        or hashlib.sha256(tokens.numpy().tobytes()).hexdigest() != frozen["token_hashes"]["validation"]
    ):
        raise ValueError("PG-19 validation token identity mismatch")
    inputs = tokens[:, :512]
    transcript = "".join(f"{r} " + " ".join(map(str, inputs[r].tolist())) + "\n" for r in WARMUP + MEASURE)
    return transcript, {
        "dataset": "pg19",
        "split": "validation",
        "warmup_rows": WARMUP,
        "measured_rows": MEASURE,
        "prompt_tokens": 512,
        "decode_tokens": 64,
        "batch_size": 1,
        "tokenization": "Frozen HF input IDs, no BOS added",
        "validation_tensor_sha256": frozen["token_hashes"]["validation"],
        "prompt_ids_sha256": hashlib.sha256(inputs[MEASURE].numpy().tobytes()).hexdigest(),
        "clock": "steady_clock wall time, llama_synchronize before and after each phase",
        "prefill": "Prefill pre-tokenized IDs + first token, no load or KV reset",
        "decode": "64 further steps, greedy CPU argmax over native output logits, ignore EOS",
        "cache": "F16 KV, reset and cleared for every independent request",
        "flash_attention": True,
        "cpu_threads": 4,
        "aggregation": "Median across seven prompts per GPU and model",
    }


def device(gpu):
    fields = ["index", "name", "uuid", "driver_version", "pci.bus_id", "memory.free", "utilization.gpu"]
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    props = dict(zip(fields, map(str.strip, raw.split(",")), strict=True))
    if int(props["index"]) != gpu or int(props["memory.free"]) < 18000:
        raise ValueError(f"GPU unavailable: {props}")
    return props


def measure(worker, transcript, gpu, ratio, weights):
    info = device(gpu)
    path = weights["model_path"]
    print(f"GPU {gpu} running {path}", flush=True)
    job = subprocess.run(
        [worker, path],
        input=transcript,
        capture_output=True,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=info["uuid"]),
        timeout=300,
    )
    if job.returncode or "offloaded 33/33 layers to GPU" not in job.stderr:
        raise RuntimeError(
            f"Did not confirm all 33 native layers on GPU (exit {job.returncode}):\n{job.stderr[-3000:]}"
        )
    identity, *data = map(json.loads, job.stdout.splitlines())
    if identity["device_id"].lower()[-12:] != info["pci.bus_id"].lower()[-12:]:
        raise ValueError(f"PCI device mismatch {identity} vs {info}")
    if [s["row"] for s in data] != WARMUP + MEASURE or any(
        len(s["generated"]) != 65 or not all(0 <= v < 32000 for v in s["generated"]) for s in data
    ):
        raise ValueError("Unexpected token count or row order")
    for sample in data:
        ids = sample.pop("generated")
        sample["generated_ids_sha256"] = hashlib.sha256(
            torch.tensor(ids, dtype=torch.long).numpy().tobytes()
        ).hexdigest()
    samples = data[len(WARMUP) :]
    ttft = [s["prefill_ms"] for s in samples]
    decode = [s["decode_ms"] for s in samples]
    if not all(math.isfinite(x) and x > 0 for x in ttft + decode):
        raise ValueError("Non-positive or invalid time")
    row = {
        "gpu": gpu,
        "device": info,
        "method": "FP16" if ratio is None else "GGUF_Automatic",
        "budget_ratio": ratio,
        "model_path": path,
        "model_sha256": weights["sha256"],
        "offloaded_layers": 33,
        "device_id": identity["device_id"],
        "prefill_ms": ttft,
        "decode_ms": decode,
        "warmup": data[: len(WARMUP)],
        "generated_ids_sha256": [s["generated_ids_sha256"] for s in samples],
        "median_prefill_ms": statistics.median(ttft),
        "median_decode_ms": statistics.median(decode),
        "median_tokens_per_second": statistics.median(64000 / x for x in decode),
    }
    print(
        f"GPU {gpu} {ratio}: {row['median_prefill_ms']:.3f} ms, "
        f"{row['median_tokens_per_second']:.2f} tok/s",
        flush=True,
    )
    return row


def main():
    frozen = json.loads(FREEZE.read_text())
    models = [(None, frozen["fp16_bridge"])] + [(r["budget_ratio"], r["bridge"]) for r in frozen["variants"]]
    if [m[0] for m in models] != [None, 1.0, 0.95, 0.9]:
        raise ValueError("Unexpected PG-19 variants")
    transcript, protocol = prompts(frozen)
    dependencies = {
        name: digest
        for name, digest in frozen["source"]["native_binaries"].items()
        if Path(name).name.startswith(("libggml", "libllama.so"))
    }
    for name, digest in dependencies.items():
        if sha(LLAMA / name) != digest:
            raise ValueError(f"Changed native library {name}")
    models_in_host = [Path(m["model_path"]) for _, m in models]
    print("Checking frozen GGUF file hashes", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        if list(pool.map(sha, models_in_host)) != [m["sha256"] for _, m in models]:
            raise ValueError("GGUF artifact identity mismatch")
    measurements = {
        "engine": "llama.cpp CUDA",
        "commit": frozen["source"]["commit"],
        "libraries": dependencies,
        "freeze_sha256": sha(FREEZE),
        "protocol": protocol,
        "runner_sha256": sha(__file__),
        "worker_cpp_sha256": sha(CPP),
        "rows": [],
    }
    with tempfile.TemporaryDirectory(prefix="native-gguf-inference-") as tmp:
        worker = Path(tmp) / "worker"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-I",
                LLAMA / "include",
                "-I",
                LLAMA / "ggml/include",
                CPP,
                "-L",
                LIB,
                f"-Wl,-rpath,{LIB}",
                "-lllama",
                "-lggml",
                "-lggml-base",
                "-o",
                worker,
            ],
            check=True,
        )
        measurements["worker_sha256"] = sha(worker)
        for gpu in (0, 1):
            for ratio, weights in models if gpu == 0 else reversed(models):
                measurements["rows"].append(measure(worker, transcript, gpu, ratio, weights))
    measurements["status"] = "completed"
    TARGET.parent.mkdir(exist_ok=True, parents=True)
    TARGET.write_text(json.dumps(measurements, indent=2, allow_nan=False) + "\n")
    print(TARGET, flush=True)


if __name__ == "__main__":
    main()
