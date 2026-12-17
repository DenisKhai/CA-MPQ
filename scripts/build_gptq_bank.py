#!/usr/bin/env python3
"""Build a packed W4-anchored GPTQ bank on one explicitly selected GPU.

Example:
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/build_gptq_bank.py \
  --calibration data/ca_mpq_v2/wikitext2/calibration.pt \
  --output /dev/shm/ca-mpq-v2/wikitext2/bank
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from adaptive_quant.artifacts import write_json
from adaptive_quant.gptq_bank import build_bank
from adaptive_quant.models import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "models/llama2-7b")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1"):
        raise RuntimeError("Explicitly select one physical GPU via CUDA_VISIBLE_DEVICES=0 or 1")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required")
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(42)
    calibration = torch.load(args.calibration, map_location="cpu", weights_only=True)
    settings = {
        "kind": "hf",
        "name": str(args.model),
        "device": "cuda:0",
        "dtype": "float16",
        "attn_implementation": "sdpa",
        "local_files_only": True,
        "revision": "01c7f73d771dfac7d292323805ebc428287df4f9",
    }
    model, _, model_metadata = load_model(settings)
    metadata = build_bank(model, calibration, args.output)
    metadata["model_provenance"] = model_metadata
    metadata["physical_gpu"] = int(os.environ["CUDA_VISIBLE_DEVICES"])
    metadata["calibration_file"] = str(args.calibration.resolve())
    write_json(args.output / "manifest.json", metadata)
    print(
        json.dumps(
            {
                key: metadata[key]
                for key in (
                    "status",
                    "completed_candidates",
                    "completed_blocks",
                    "build_seconds",
                    "total_payload_by_uniform_bits",
                    "total_serialized_candidate_bytes",
                )
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
