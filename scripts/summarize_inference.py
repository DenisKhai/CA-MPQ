"""Validate paired inference logs and compute median latency and throughput."""

import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .metrics import check, matches_source
else:
    from metrics import check, matches_source

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "results/ca_mpq_v2"
LOGS = SERIES / "inference"
HF = "Transformers"
NATIVE = "llama.cpp"
LAYOUT = [
    (HF, "FP16", None, "FP16"),
    (HF, "GPTQ_bank_W4", None, "GPTQ W4"),
    (HF, "GPTQ_bank_W4+E8", None, "GPTQ W4 + E8"),
    (HF, "AWQ_W4_G128", None, "AWQ W4"),
    *((HF, "adaptive_ca", b, "CA-MPQ+") for b in (1.0, 0.95, 0.90)),
    (NATIVE, "FP16", None, "FP16"),
    *((NATIVE, "GGUF_Automatic", b, "Automatic") for b in (1.0, 0.95, 0.90)),
]


def verify_packed_sources(left, right, comparison_hash, data_hash, *, archived=False):
    """Bind the two runs to one another and to the PG-19 quality measurements."""
    check(left == right, "Packed benchmark inputs differ across GPUs")
    check(left["results/ca_mpq_v2/comparison.json"] == comparison_hash, "Quality comparison changed")
    check(left["data/ca_mpq_v2/pg19/data_manifest.json"] == data_hash, "PG-19 data changed")
    if not archived:
        for name, value in left.items():
            check(matches_source(ROOT, name, value), f"Benchmark input changed: {name}")


def verify_native_sources(log, comparison, *, archived=False):
    """Bind the timed GGUF weights to the models evaluated on PG-19."""
    selection = "results/ca_mpq_v2/pg19/automatic/frozen_automatic.json"
    sources = comparison["sources"]
    check(log["freeze_sha256"] == sources[selection]["sha256"], "GGUF selection changed")
    hashes = {
        row["budget_ratio"]: row["bridge"]["sha256"]
        for row in comparison["datasets"]["pg19"]["rows"]
        if row["method"] == "GGUF_Automatic"
    }
    if archived:
        # Only the native timing log records the FP16 conversion in the saved results.
        fp16 = {row["model_sha256"] for row in log["rows"] if row["method"] == "FP16"}
        check(len(fp16) == 1, "FP16 GGUF weights differ across GPUs")
        hashes[None] = fp16.pop()
    else:
        raw = (ROOT / selection).read_bytes()
        check(sha256(raw).hexdigest() == log["freeze_sha256"], "GGUF selection changed")
        frozen = json.loads(raw)
        check(frozen["source"]["commit"] == log["commit"], "GGUF engine changed")
        check(
            frozen["token_hashes"]["validation"] == log["protocol"]["validation_tensor_sha256"],
            "GGUF validation data changed",
        )
        check(
            frozen["data_manifest_sha256"] == sources["data/ca_mpq_v2/pg19/data_manifest.json"]["sha256"],
            "GGUF input data changed",
        )
        check(
            hashes == {v["budget_ratio"]: v["bridge"]["sha256"] for v in frozen["variants"]},
            "GGUF weights changed",
        )
        hashes[None] = frozen["fp16_bridge"]["sha256"]
        for suffix, key in (("py", "runner_sha256"), ("cpp", "worker_cpp_sha256")):
            check(
                matches_source(ROOT, f"scripts/benchmark_gguf_inference.{suffix}", log[key]),
                "Native benchmark source changed",
            )
    return hashes


def summarize(*, archived=False):
    """Check measurements, requiring the original workspace for new benchmark runs."""
    paths = [LOGS / name for name in ("packed_gpu0.json", "packed_gpu1.json", "gguf.json")]
    logs = [json.loads(path.read_text()) for path in paths]
    raw = (SERIES / "comparison.json").read_bytes()
    comparison = json.loads(raw)
    evidence = comparison["datasets"]["pg19"]["rows"]
    verify_packed_sources(
        logs[0]["sources"],
        logs[1]["sources"],
        sha256(raw).hexdigest(),
        comparison["sources"]["data/ca_mpq_v2/pg19/data_manifest.json"]["sha256"],
        archived=archived,
    )
    gg_hashes = verify_native_sources(logs[2], comparison, archived=archived)
    expected = {
        "dataset": "pg19",
        "split": "validation",
        "prompt_tokens": 512,
        "decode_tokens": 64,
        "warmup_rows": [7, 8],
        "measured_rows": list(range(7)),
        "batch_size": 1,
        "validation_tensor_sha256": logs[0]["protocol"]["validation_tensor_sha256"],
        "prompt_ids_sha256": logs[0]["protocol"]["prompt_ids_sha256"],
    }
    devices, records = {}, {}
    for path, data in zip(paths, logs, strict=True):
        protocol = data["protocol"]
        check(
            data["status"] == "completed" and all(protocol[k] == v for k, v in expected.items()),
            f"Protocol mismatch in {path}",
        )
        if path.name == "gguf.json":
            engine = NATIVE
        else:
            engine = HF
            check(path.stem == f"packed_gpu{data['device']['index']}", f"Wrong GPU log: {path}")
        for r in data["rows"]:
            gpu, method, ratio = r["gpu"], r["method"], r["budget_ratio"]
            key = (engine, method, ratio, gpu)
            dev = data["device"] if engine == HF else r["device"]
            check(
                int(dev["index"]) == gpu
                and devices.setdefault(gpu, dev["uuid"]) == dev["uuid"]
                and "A100 80GB" in dev["name"]
                and key not in records,
                f"Device or row mismatch {key}",
            )
            if engine == NATIVE:
                check(r["offloaded_layers"] == 33 and gg_hashes[ratio] == r["model_sha256"], "GGUF mismatch")
            else:
                (ref,) = (x for x in evidence if x["method"] == method and x.get("budget_ratio") == ratio)
                check(
                    r["source"]["payload_bytes"] == ref["payload_bytes"]
                    and r["validation"]["graph_eager_first_four_ids_match"]
                    and abs(r["validation"]["nll_block_0"] - ref["validation"]["block_losses"][0]) < 2e-5,
                    f"Wrong packed model: {key}",
                )
            first, dec = r["prefill_ms"], r["decode_ms"]
            check(
                len(first) == len(dec) == len(r["generated_ids_sha256"]) == 7
                and [w["row"] for w in r["warmup"]] == [7, 8]
                and all(math.isfinite(x) and x > 0 for x in first + dec),
                f"Incomplete timing: {key}",
            )
            rate = median(64000 / x for x in dec)
            check(
                rate == r["median_tokens_per_second"]
                and median(first) == r["median_prefill_ms"]
                and median(dec) == r["median_decode_ms"],
                f"Wrong medians: {key}",
            )
            records[key] = r
    check(len(records) == 2 * len(LAYOUT) and len(set(devices.values())) == 2, "Incomplete GPU pairs")
    rows = []
    for engine, method, ratio, label in LAYOUT:
        pair = [records[engine, method, ratio, g] for g in (0, 1)]
        check(
            pair[0]["generated_ids_sha256"] == pair[1]["generated_ids_sha256"],
            f"Generated sequences differ across identical GPUs: {engine}/{method}/{ratio}",
        )
        rows.append(
            dict(
                engine=engine,
                method=label,
                beta=ratio,
                **{
                    f"gpu{g}_{s}": row[k]
                    for g, row in enumerate(pair)
                    for s, k in (
                        ("first_ms", "median_prefill_ms"),
                        ("tokens_per_second", "median_tokens_per_second"),
                    )
                },
            )
        )
    return rows, paths, expected


def write_summary():
    rows, paths, protocol = summarize()
    csv_path = LOGS / "speed.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows, paths + [csv_path], protocol


if __name__ == "__main__":
    for row in write_summary()[0]:
        print(row)
