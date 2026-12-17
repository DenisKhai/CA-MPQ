#!/usr/bin/env python3
"""Download only the pinned original Llama 2 7B checkpoint, using existing auth."""

import json
import os
from pathlib import Path

os.environ.setdefault("HF_XET_CACHE", str(Path(".cache/xet").resolve()))
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
from huggingface_hub import snapshot_download

MODEL = "meta-llama/Llama-2-7b-hf"
REVISION = "01c7f73d771dfac7d292323805ebc428287df4f9"

if __name__ == "__main__":
    destination = Path("models/llama2-7b")
    snapshot_download(
        MODEL,
        revision=REVISION,
        local_dir=destination,
        cache_dir=".cache/huggingface",
        max_workers=4,
        allow_patterns=["*.json", "*.model", "*.safetensors"],
    )
    (destination / "download_provenance.json").write_text(
        json.dumps({"repository": MODEL, "revision": REVISION, "original_weights": True}, indent=2)
    )
    print(f"Downloaded {MODEL} at {REVISION} to {destination}", flush=True)
