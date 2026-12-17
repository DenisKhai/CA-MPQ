#!/usr/bin/env python3
"""CPU-only integrity audit of a completed, actually saved frozen GPTQ bank.

Rehashes every packed file and checks payload buffers, sizes, sources and
shared W/H provenance. The build's exact FP16 roundtrip assertions are audited;
GPU reconstruction of every candidate is separately performed by load_bank.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from adaptive_quant.artifacts import file_sha256 as sha
from adaptive_quant.evaluation import tensor_hash
from adaptive_quant.gptq_bank import UPSTREAM_COMMIT, FORMAT, PACKED_FORMAT


def audit(directory, calibration):
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    original = manifest_path.read_bytes()
    meta = json.loads(original)
    blocks = torch.load(calibration, map_location="cpu", weights_only=True)
    names = meta["names"]
    checks = {}
    checks["completed_224_matrices_672_candidates_32_blocks"] = (
        meta["status"] == "completed"
        and meta["format"] == FORMAT
        and len(set(names)) == len(names) == len(meta["matrices"]) == 224
        and meta["completed_candidates"] == 672
        and meta["completed_blocks"] == 32
    )
    checks["three_bits_and_group128"] = meta["bit_options"] == [3, 4, 5] and meta["group_size"] == 128
    checks["calibration_identity_32_by_513"] = (
        list(blocks.shape) == meta["calibration_shape"] == [32, 513]
        and tensor_hash(blocks) == meta["calibration_hash"]
        and meta["calibration_input_tokens"] == 16384
        and meta["calibration_alignment"] == "input_ids=calibration_blocks[:, :-1]"
    )
    checks["source_commit"] = (
        meta["source"]["commit"]
        == UPSTREAM_COMMIT
        == subprocess.check_output(
            ["git", "-C", str(ROOT / "vendor/gptq"), "rev-parse", "HEAD"], text=True
        ).strip()
    )
    checks["upstream_sources_unmodified"] = not subprocess.check_output(
        ["git", "-C", str(ROOT / "vendor/gptq"), "diff", "--", "gptq.py", "quant.py", "llama.py"]
    )
    checks["source_hashes"] = all(
        sha(ROOT / "vendor/gptq" / name) == digest for name, digest in meta["source"]["source_hashes"].items()
    )
    checks["bank_adapter_hash"] = (
        sha(ROOT / "adaptive_quant/gptq_bank.py") == meta["source"]["adapter_sha256"]
    )
    checks["fixed_source_assertions"] = meta["fixed_weights_unchanged"] is True
    checks["fixed_payload_sum"] = meta["fixed_weight_bytes"] == sum(
        item["bytes"] for item in meta["fixed_manifest"].values()
    )
    checks["w4_anchor_parameters"] = meta["parameters"] == {
        "perchannel": True,
        "symmetric": False,
        "mse": False,
        "damp_percent": 0.01,
        "block_size": 128,
        "act_order": True,
        "static_groups": True,
        "true_sequential_anchor": True,
        "anchor_bits": 4,
    }
    checks["exact_roundtrip_build_assertion"] = meta["all_candidates_exact_fp16_roundtrip"] is True
    matrix_checks = []
    file_checks = []
    files = set()
    observed_payload = {bit: meta["fixed_weight_bytes"] for bit in (3, 4, 5)}
    serialized_bytes = 0
    for name in names:
        entries = meta["matrices"][name]
        matrix_checks.append(
            set(entries) == {"3", "4", "5"}
            and len({entry["original_weight_sha256"] for entry in entries.values()}) == 1
            and len({entry["raw_hessian_sha256"] for entry in entries.values()}) == 1
        )
        for bit in (3, 4, 5):
            entry = entries[str(bit)]
            path = (directory / entry["file"]).resolve()
            if directory not in path.parents:
                raise ValueError("Candidate escapes its bank directory")
            files.add(path)
            good = sha(path) == entry["file_sha256"] and path.stat().st_size == entry["serialized_bytes"]
            payload = torch.load(path, map_location="cpu", weights_only=True)
            rows, columns = entry["shape"]
            groups = math.ceil(columns / 128)
            good &= (
                payload["format"] == PACKED_FORMAT
                and payload["shape"] == entry["shape"]
                and payload["bits"] == bit == entry["bits"]
                and payload["group_size"] == 128
                and payload["codes"].dtype == torch.uint8
                and payload["codes"].ndim == 1
                and payload["codes"].numel() == math.ceil(rows * columns * bit / 8)
                and payload["scales"].dtype == torch.float32
                and payload["zeros"].dtype == torch.uint8
                and list(payload["scales"].shape) == list(payload["zeros"].shape) == [rows, groups]
            )
            for key, prefix in (("codes", "codes"), ("scales", "scales"), ("zeros", "zero_points")):
                tensor = payload[key]
                good &= tensor_hash(tensor) == entry[prefix + "_sha256"]
                good &= tensor.numel() * tensor.element_size() == entry[prefix + "_bytes"]
            size = sum(
                payload[key].numel() * payload[key].element_size() for key in ("codes", "scales", "zeros")
            )
            good &= (
                size == entry["payload_bytes"]
                and entry["g_idx_bytes"] == 0
                and entry["exact_fp16_roundtrip"] is True
                and entry["calibration_sequences"] == 32
            )
            observed_payload[bit] += size
            serialized_bytes += path.stat().st_size
            file_checks.append(bool(good))
            del payload
    checks["all_224_matrices_share_original_w_and_raw_h_between_bits"] = all(matrix_checks)
    checks["all_672_actual_files_and_buffer_hashes_and_sizes"] = len(file_checks) == 672 and all(file_checks)
    checks["exact_candidate_file_set"] = len(files) == 672 and files == set(
        (directory / "matrices").glob("*.pt")
    )
    checks["uniform_payloads_actual_tensor_sums"] = {
        str(bit): size for bit, size in observed_payload.items()
    } == meta["total_payload_by_uniform_bits"]
    checks["serialized_total"] = serialized_bytes == meta["total_serialized_candidate_bytes"]
    checks["wall_time_contains_algorithm_and_packing"] = (
        meta["build_seconds"] >= meta["fasterquant_seconds"] + meta["packing_verification_save_seconds"]
    )
    checks["bank_metadata_unchanged"] = original == manifest_path.read_bytes()
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "manifest_sha256": sha(manifest_path),
        "verifier_sha256": sha(__file__),
        "candidate_files_checked": len(file_checks),
        "source_commit": meta["source"]["commit"],
        "payload_by_uniform_bits": meta["total_payload_by_uniform_bits"],
        "candidate_files_bytes": serialized_bytes,
        "build_seconds": meta["build_seconds"],
        "scope": "Independent CPU file/buffer hashing and payload/provenance checks; exact FP16 roundtrip assertions audited from the build. load_bank separately replays reconstruction and checks every FP16 tensor hash on GPU.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("wikitext2", "pg19"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(
        Path("/dev/shm/ca-mpq-v2") / args.dataset / "bank",
        ROOT / "data/ca_mpq_v2" / args.dataset / "calibration.pt",
    )
    path = ROOT / "results/verification" / f"gptq_bank_v2_{args.dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
