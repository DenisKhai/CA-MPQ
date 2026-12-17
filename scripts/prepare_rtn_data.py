#!/usr/bin/env python3
"""Prepare and strictly verify real WikiText-2/PG19 data with Llama 2 tokens.

Run from the checkout with ``.venv/bin/python scripts/prepare_rtn_data.py``.
Only tokenizer files and the required source documents are downloaded. The
existing Hugging Face login is used; HF_HOME is deliberately left unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive_quant.data import SPLITS, prepare_data
from adaptive_quant.models import LLAMA2_MODEL


LLAMA2_REVISION = "01c7f73d771dfac7d292323805ebc428287df4f9"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("wikitext2", "pg19"), default=["wikitext2", "pg19"])
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--source-cache-dir", type=Path, default=Path(".cache/rtn-data"))
    parser.add_argument("--model-revision", default=LLAMA2_REVISION)
    parser.add_argument(
        "--tokenizer-path", type=Path, help="Use the already downloaded original local tokenizer"
    )
    parser.add_argument("--wikitext-revision", default="main")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--calibration-samples", type=int, default=12)
    parser.add_argument("--validation-samples", type=int, default=4)
    parser.add_argument("--test-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require tokenizer files to already be cached; datasets still use their source/cache.",
    )
    args = parser.parse_args()
    local_tokenizer = args.tokenizer_path
    if local_tokenizer is None and (Path("models/llama2-7b") / "tokenizer.json").exists():
        local_tokenizer = Path("models/llama2-7b")
    tokenizer = AutoTokenizer.from_pretrained(
        str(local_tokenizer) if local_tokenizer else LLAMA2_MODEL,
        revision=args.model_revision,
        cache_dir=str(args.cache_dir),
        local_files_only=bool(local_tokenizer) or args.local_files_only,
        trust_remote_code=False,
    )
    for name in args.datasets:
        destination = args.output_root / f"llama2_{name}_pilot"
        config = {
            "seed": args.seed,
            "dataset": {
                "name": name,
                "seq_len": args.seq_len,
                "samples": {
                    "calibration": args.calibration_samples,
                    "validation": args.validation_samples,
                    "test": args.test_samples,
                },
                "cache_dir": str(args.source_cache_dir),
            },
        }
        if name == "wikitext2":
            config["dataset"]["revision"] = args.wikitext_revision
        data = prepare_data(config, tokenizer, destination)
        manifest_path = destination / "data_manifest.json"
        # Record the tokenizer checkpoint in addition to the vocabulary hash.
        manifest = data["manifest"]
        manifest["tokenizer"]["repository"] = LLAMA2_MODEL
        manifest["tokenizer"]["revision"] = args.model_revision
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="prepared-data-verification-") as temporary:
            loaded = prepare_data({"prepared_dir": str(destination)}, tokenizer, temporary)
            for split in SPLITS:
                if not torch.equal(data[split], loaded[split]):
                    raise RuntimeError(f"Prepared artifact round-trip mismatch for {name}/{split}")
        print(
            json.dumps(
                {
                    "dataset": name,
                    "manifest": str(manifest_path),
                    "verified": True,
                    "source": manifest["source"],
                    "splits": {
                        split: {
                            key: manifest["splits"][split][key]
                            for key in ("shape", "evaluated_tokens", "tensor_sha256")
                        }
                        for split in SPLITS
                    },
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
