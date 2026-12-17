#!/usr/bin/env python3
"""Batch-one generation on PG-19 with the frozen Llama 2 7B weight selections."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/ca_mpq_v2"
DATA = ROOT / "data/ca_mpq_v2/pg19"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/inference-triton"))

import torch
import transformers
from transformers import StaticCache
import triton
from adaptive_quant.artifacts import file_sha256 as sha
from adaptive_quant.evaluation import tensor_hash
from inference_kernels import PackedEmbedding, PackedLinear
from inference_weights import iter_weights

WARMUP = [7, 8]
MEASURE = list(range(7))
LENGTH, STEPS = 512, 64
METHODS = {
    "FP16": ("FP16", None),
    "GPTQ W4": ("GPTQ_bank_W4", None),
    "GPTQ W4 + E8": ("GPTQ_bank_W4+E8", None),
    "CA-MPQ+ 1.00": ("adaptive_ca", 1.0),
    "CA-MPQ+ 0.95": ("adaptive_ca", 0.95),
    "CA-MPQ+ 0.90": ("adaptive_ca", 0.90),
    "AWQ W4": ("AWQ_W4_G128", None),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def prompts():
    manifest = DATA / "data_manifest.json"
    frozen = json.loads((BASE / "pg19/frozen_selection.json").read_text())
    check(sha(manifest) == frozen["data_manifest_sha256"], "Data manifest changed")
    val = json.loads(manifest.read_text())["splits"]["validation"]
    check(sha(DATA / "validation.pt") == val["artifact_sha256"], "Bad validation file")
    rows = torch.load(DATA / "validation.pt", map_location="cpu", weights_only=True)
    check(
        tuple(rows.shape) == (16, LENGTH + 1)
        and rows.dtype == torch.long
        and tensor_hash(rows) == val["tensor_sha256"]
        and rows.min() >= 0
        and rows.max() < 32000,
        "Invalid PG-19 token IDs",
    )
    return rows, {
        "dataset": "pg19",
        "split": "validation",
        "warmup_rows": WARMUP,
        "measured_rows": MEASURE,
        "batch_size": 1,
        "prompt_tokens": LENGTH,
        "decode_tokens": STEPS,
        "validation_tensor_sha256": tensor_hash(rows),
        "prompt_ids_sha256": tensor_hash(rows[MEASURE, :LENGTH]),
        "clock": "perf_counter_ns with CUDA synchronization at both phase boundaries",
        "prefill": "512 GPU-resident IDs to first greedy ID on device, no load or KV reset",
        "decode": "64 subsequent autoregressive steps, GPU argmax, ignore EOS",
        "cache": "FP16 StaticCache, cleared before each prompt, causal mask for 576 positions",
        "engine": "Transformers SDPA + CUDA graphs, FP16 activations, cuBLAS for dense linear",
        "packed_weights": "G128, per-projection unpack to FP16 for multi-token inputs, fused Triton GEMV "
        "for single-token inputs including W8 head, AWQ layout repacked on load",
        "aggregation": "Median across seven prompts per GPU and model",
    }


def validate(model, row, expected):
    """Compare prompt NLL to the frozen full-precision restoration and GEMV to dense GEMV."""
    logits = model(input_ids=row[None, :-1], use_cache=False).logits[0]
    loss = torch.nn.functional.cross_entropy(logits.float(), row[1:]).item()
    delta = abs(loss - expected["validation"]["block_losses"][0])
    check(delta < 2e-5, f"Validation NLL changed: {loss} (absolute error {delta})")
    errors = {}
    for mod in model.modules():
        if not isinstance(mod, PackedLinear):
            continue
        key = f"{type(mod).__name__}/W{mod.bits}/{mod.in_features}/{mod.out_features}"
        if key in errors:
            continue
        ref = mod.dense()
        if isinstance(mod, PackedEmbedding):
            check(torch.equal(mod(row), ref[row]), "W8 embedding lookup failed")
            errors[key] = 0.0
        else:
            x = torch.randn(1, 1, mod.in_features, device=row.device, dtype=torch.float16)
            y_ref = torch.nn.functional.linear(x, ref).float()
            y = mod(x).float()
            err = float(torch.linalg.vector_norm(y - y_ref) / torch.linalg.vector_norm(y_ref))
            check(err < 0.001, f"GEMV error {err} on {key}")
            errors[key] = err
        del ref
    return {"nll_block_0": loss, "abs_nll_delta": delta, "gemv_relative_l2": errors}


class GreedyDecoder:
    """Capture prefill and one decoding step with positions and token feedback on device."""

    def __init__(self, model, example):
        self.model = model
        self.cache = StaticCache(config=model.config, max_cache_len=LENGTH + STEPS)
        device = example.device
        self.ids = torch.empty((1, LENGTH), device=device, dtype=torch.long)
        self.pos = torch.empty(1, device=device, dtype=torch.long)
        self.token = torch.empty((1, 1), device=device, dtype=torch.long)
        self.output = torch.empty(STEPS + 1, device=device, dtype=torch.long)
        self.keys = torch.arange(LENGTH + STEPS, device=device)
        self.prefix = self.keys[:LENGTH]
        self.causal = (self.keys[None, :] <= self.prefix[:, None])[None, None]
        self.prepare(example)
        self.prefill()
        for _ in range(3):
            self.step()
        eager = self.output[:4].clone()
        self.prepare(example)
        self.pre_graph, self.step_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.pre_graph, stream=torch.cuda.current_stream()):
            self.prefill()
        self.pre_graph.replay()
        with torch.cuda.graph(self.step_graph, stream=torch.cuda.current_stream()):
            self.step()
        for _ in range(3):
            self.step_graph.replay()
        check(torch.equal(self.output[:4], eager), "CUDA graph generated different tokens than eager replay")

    def prepare(self, prompt):
        self.cache.reset()
        self.ids.copy_(prompt[None])
        self.output.fill_(-1)
        self.pos.fill_(LENGTH)

    def predict(self, ids, positions, mask):
        logits = self.model(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=self.cache,
            use_cache=True,
            cache_position=positions,
            logits_to_keep=1,
        ).logits
        self.token.copy_(logits.argmax(-1))

    def prefill(self):
        self.predict(self.ids, self.prefix, self.causal)
        self.output[:1].copy_(self.token.reshape(1))

    def step(self):
        self.predict(self.token, self.pos, (self.keys <= self.pos)[None, None, None, :])
        self.output.index_copy_(0, self.pos - (LENGTH - 1), self.token.reshape(1))
        self.pos.add_(1)

    def timed_request(self, prompt):
        self.prepare(prompt)
        torch.cuda.synchronize()
        start = perf_counter_ns()
        self.pre_graph.replay()
        torch.cuda.synchronize()
        first = perf_counter_ns()
        for _ in range(STEPS):
            self.step_graph.replay()
        torch.cuda.synchronize()
        finish = perf_counter_ns()
        ids = self.output.cpu()
        check(
            self.pos.item() == LENGTH + STEPS and ids.min() >= 0 and ids.max() < 32000,
            "Incorrect positions or generated token count",
        )
        return {
            "prefill_ms": (first - start) / 1e6,
            "decode_ms": (finish - first) / 1e6,
            "generated_ids_sha256": tensor_hash(ids),
        }


@torch.inference_mode()
def measure(label, model, tokens, expected, gpu):
    source = dict(model.benchmark_source)
    check(source["payload_bytes"] == expected["payload_bytes"], "Wrong model payload")
    verification = validate(model, tokens[0], expected)
    decoder = GreedyDecoder(model, tokens[WARMUP[0], :LENGTH])
    verification["graph_eager_first_four_ids_match"] = True
    print(f"GPU {gpu} {label}: validation passed, starting warm-up", flush=True)
    samples = [dict(row=i, **decoder.timed_request(tokens[i, :LENGTH])) for i in WARMUP + MEASURE]
    measured = samples[len(WARMUP) :]
    ttft = [s["prefill_ms"] for s in measured]
    decode = [s["decode_ms"] for s in measured]
    check(all(math.isfinite(x) and x > 0 for x in ttft + decode), "Invalid timing")
    result = {
        "gpu": gpu,
        "label": label,
        "method": expected["method"],
        "budget_ratio": expected.get("budget_ratio"),
        "source": source,
        "validation": verification,
        "prefill_ms": ttft,
        "decode_ms": decode,
        "warmup": samples[: len(WARMUP)],
        "generated_ids_sha256": [s["generated_ids_sha256"] for s in measured],
        "median_prefill_ms": median(ttft),
        "median_decode_ms": median(decode),
        "median_tokens_per_second": median(STEPS * 1000 / x for x in decode),
    }
    print(
        f"GPU {gpu} {label}: {median(ttft):.2f} ms TTFT, " f"{result['median_tokens_per_second']:.2f} tok/s",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, type=int, choices=[0, 1])
    gpu = parser.parse_args().gpu
    fields = ["index", "name", "uuid", "driver_version", "pci.bus_id", "memory.free", "utilization.gpu"]
    info = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    hardware = dict(zip(fields, map(str.strip, info.split(",")), strict=True))
    os.environ["CUDA_VISIBLE_DEVICES"] = hardware["uuid"]
    check(
        int(hardware["index"]) == gpu
        and int(hardware["memory.free"]) > 21000
        and torch.cuda.device_count() == 1,
        f"GPU unavailable: {hardware}",
    )
    check(
        str(torch.cuda.get_device_properties(0).uuid).lower() == hardware["uuid"][4:].lower(),
        "Unexpected physical GPU",
    )
    torch.manual_seed(20261216)
    torch.set_num_threads(4)
    blocks, protocol = prompts()
    evidence = BASE / "comparison.json"
    records = json.loads(evidence.read_text())["datasets"]["pg19"]["rows"]
    sources = [
        Path(__file__).resolve(),
        ROOT / "adaptive_quant/artifacts.py",
        ROOT / "scripts/inference_kernels.py",
        ROOT / "scripts/inference_weights.py",
        evidence,
        DATA / "data_manifest.json",
    ]
    result = {
        "engine": "Transformers + Triton",
        "torch": torch.__version__,
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "device": hardware,
        "sources": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "protocol": protocol,
        "rows": [],
    }
    print(f"GPU {gpu}: loading frozen weights", flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        tokens = blocks.cuda()
        for label, model in iter_weights("pg19", "cuda:0"):
            method, ratio = METHODS[label]
            (row,) = (r for r in records if r["method"] == method and r.get("budget_ratio") == ratio)
            result["rows"].append(measure(label, model, tokens, row, gpu))
            gc.collect()
            torch.cuda.empty_cache()
    check([r["label"] for r in result["rows"]] == list(METHODS), "Incomplete experiment")
    result["status"] = "completed"
    dest = BASE / "inference" / f"packed_gpu{gpu}.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)
    print(dest, flush=True)


if __name__ == "__main__":
    main()
