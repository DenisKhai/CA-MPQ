#!/usr/bin/env python3
"""Reload a completed durable export and verify all 8192 validation tokens.

Creates the HF architecture from the export's config, without opening original
weight files or the temporary GPTQ bank. Run only on an explicitly assigned GPU.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import no_init_weights

from adaptive_quant.evaluation import tensor_hash
import export_ca_mpq_v2 as export_module
from export_ca_mpq_v2 import load_export, read_json
from adaptive_quant.artifacts import file_sha256 as sha
from metrics import matches_source
from run_ca_mpq_v2 import evaluate_blocks


def verify(dataset, tolerance=2e-6):
    folder = ROOT / "results/ca_mpq_v2" / dataset
    directory = folder / "export"
    manifest_path = directory / "manifest.json"
    meta = read_json(manifest_path)
    frozen_path = folder / "frozen_selection.json"
    test_path = folder / "test_results.json"
    frozen, tested = read_json(frozen_path), read_json(test_path)
    if tested["status"] != "completed" or tested["frozen_selection_sha256"] != sha(frozen_path):
        raise ValueError("Export verification requires completed frozen test results")
    if meta["provenance"]["frozen_selection_sha256"] != sha(frozen_path) or meta["provenance"][
        "test_results_sha256"
    ] != sha(test_path):
        raise ValueError("Export source identities changed")
    if not matches_source(ROOT, "scripts/export_ca_mpq_v2.py", meta["exporter_sha256"]):
        raise ValueError("Export implementation changed since packaging")
    selected = [
        row for row in frozen["selections"] if row["method"] == "adaptive_ca" and row["budget_ratio"] == 1.0
    ]
    if (
        len(selected) != 1
        or selected[0]["config"] != meta["config"]
        or selected[0]["payload_bytes"] != meta["payload_bytes"]
    ):
        raise ValueError("Export is not the frozen adaptive_ca beta=1 model")
    expected = selected[0]["validation"]
    data_dir = ROOT / "data/ca_mpq_v2" / dataset
    data_manifest = data_dir / "data_manifest.json"
    if sha(data_manifest) != frozen["data_manifest_sha256"]:
        raise ValueError("Frozen validation data manifest changed")
    data_record = read_json(data_manifest)["splits"]["validation"]
    blocks_path = data_dir / "validation.pt"
    blocks = torch.load(blocks_path, map_location="cpu", weights_only=True)
    if tuple(blocks.shape) != (16, 513) or blocks.dtype != torch.long:
        raise ValueError("Expected the common 16 by 513 validation token blocks")
    if (
        sha(blocks_path) != data_record["artifact_sha256"]
        or tensor_hash(blocks) != data_record["tensor_sha256"]
    ):
        raise ValueError("Validation file/tensor identity mismatch")
    if (
        tensor_hash(blocks[:, :-1]) != data_record["input_tensor_sha256"]
        or tensor_hash(blocks[:, 1:]) != data_record["target_tensor_sha256"]
    ):
        raise ValueError("Validation input/target alignment mismatch")
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    attention = meta["provenance"]["model"]["attention_implementation"]
    # This initializes architecture buffers normally, but avoids expensive random
    # parameter initialization. Every parameter is supplied by the durable export.
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=torch.float16, attn_implementation=attention
        )
    model = load_export(model, directory, device="cuda:0")
    measured = evaluate_blocks(model, blocks)
    delta = np.asarray(measured["block_losses"]) - np.asarray(expected["block_losses"])
    maximum = float(np.max(np.abs(delta)))
    nll_delta = abs(measured["loss"] - expected["loss"])
    passed = maximum <= tolerance and nll_delta <= tolerance and measured["tokens"] == 8192
    receipt = {
        "status": "passed" if passed else "failed",
        "dataset": dataset,
        "method": "adaptive_ca",
        "budget_ratio": 1.0,
        "payload_bytes": meta["payload_bytes"],
        "export_manifest_sha256": sha(manifest_path),
        "frozen_selection_sha256": sha(frozen_path),
        "data_manifest_sha256": sha(data_manifest),
        "validation_tensor_sha256": tensor_hash(blocks),
        "verifier_sha256": sha(__file__),
        "loader_sha256": sha(export_module.__file__),
        "all_exported_weight_hashes_verified": True,
        "original_weight_files_opened": False,
        "temporary_bank_opened": False,
        "validation_tokens": measured["tokens"],
        "per_block_losses_identical": bool(np.array_equal(delta, np.zeros_like(delta))),
        "max_absolute_per_block_nll_delta": maximum,
        "absolute_mean_nll_delta": nll_delta,
        "absolute_perplexity_delta": abs(measured["perplexity"] - expected["perplexity"]),
        "tolerance": tolerance,
        "expected_validation": expected,
        "measured_validation": measured,
        "runtime": {
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "attention": attention,
        },
    }
    destination = ROOT / "results/verification" / f"ca_mpq_v2_export_{dataset}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                key: receipt[key]
                for key in (
                    "status",
                    "dataset",
                    "payload_bytes",
                    "per_block_losses_identical",
                    "max_absolute_per_block_nll_delta",
                )
            },
            indent=2,
        )
    )
    if not passed:
        raise ValueError("Exported model does not reproduce frozen validation within tolerance")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("wikitext2", "pg19"), required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1") or torch.cuda.device_count() != 1:
        raise RuntimeError("Run on exactly one explicitly selected physical GPU")
    torch.set_num_threads(4)
    torch.manual_seed(20261215)
    verify(args.dataset)


if __name__ == "__main__":
    main()
