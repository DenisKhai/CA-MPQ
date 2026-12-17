#!/usr/bin/env python3
"""Freeze independent, diverse CA-MPQ-v2 data without loading a language model.

Four tensor splits contain rows of 513 real tokens. Calibration and search are
different official train documents; validation/test retain their official split.
All previously sampled documents are excluded by ID and whole-document hash.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote, urlencode

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptive_quant.artifacts import file_sha256 as file_sha
from adaptive_quant.data import _pg19_objects, _read_url, _tokenizer_metadata, _wikitext_sources
from adaptive_quant.artifacts import write_json as _write_json
from adaptive_quant.evaluation import tensor_hash

SEED = 20261215
MODEL_REVISION = "01c7f73d771dfac7d292323805ebc428287df4f9"
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
POLICY = {"calibration": "train", "search": "train", "validation": "validation", "test": "test"}
COUNTS = {"calibration": 32, "search": 8, "validation": 16, "test": 64}
CAPS = {"calibration": 2, "search": 1, "validation": 2, "test": 2}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def normalized_sha(text):
    return sha(text.replace("\r\n", "\n").strip().encode("utf-8"))


def order_key(seed, *parts):
    return sha(json.dumps([seed, *parts], ensure_ascii=False, separators=(",", ":")).encode())


def old_exclusions(root=ROOT):
    """Load the fixed document exclusions independently of any saved runs."""
    path = root / "configs/excluded_documents.json"
    exclusions = json.loads(path.read_text(encoding="utf-8"))
    documents = exclusions["documents"]
    counts = Counter(row["dataset"] for row in documents)
    ids = {(row["dataset"], row["id"]) for row in documents}
    if counts != {"pg19": 3, "wikitext2": 4} or len(ids) != len(documents):
        raise ValueError(f"Incomplete or duplicate document exclusions in {path}")
    for row in documents:
        keys = ("sha256", "raw_sha256") if row["dataset"] == "pg19" else ("sha256",)
        if not all(re.fullmatch(r"[a-f0-9]{64}", row.get(key) or "") for key in keys):
            raise ValueError(f"Invalid document digest for {row['id']}")
    return exclusions


def exclusion_sets(exclusions, dataset):
    ids = {row["id"] for row in exclusions["documents"] if row["dataset"] == dataset}
    digests = {
        row[key] for row in exclusions["documents"] for key in ("sha256", "raw_sha256") if row.get(key)
    }
    return ids, digests


def wiki_documents(cache):
    cache.mkdir(parents=True, exist_ok=True)
    paths = {split: cache / f"{split}-articles.jsonl" for split in ("train", "validation", "test")}
    metadata_path = cache / "source.json"
    if all(path.exists() for path in paths.values()) and metadata_path.exists():
        source = json.loads(metadata_path.read_text())
        for split, path in paths.items():
            if file_sha(path) != source["article_cache_sha256"][split]:
                raise ValueError(f"WikiText article cache changed: {path}")
        return {
            split: [json.loads(row) for row in path.read_text().splitlines()] for split, path in paths.items()
        }, source
    streams, source = _wikitext_sources(
        {"revision": WIKI_REVISION, "streaming": True, "subset": "wikitext-2-raw-v1"}, cache / "hf"
    )
    documents = {}
    for split, stream in streams.items():
        documents[split] = list(stream)
        for record in documents[split]:
            record.update(
                source_revision=WIKI_REVISION,
                source_split=split,
                raw_sha256=sha(record["text"].encode("utf-8")),
            )
        with paths[split].open("w") as output:
            for record in documents[split]:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"WikiText-2 {split}: {len(documents[split])} official articles cached", flush=True)
    source["article_cache_sha256"] = {split: file_sha(path) for split, path in paths.items()}
    _write_json(metadata_path, source)
    return documents, source


def pg19_items(cache):
    cache.mkdir(parents=True, exist_ok=True)
    items = {}
    for split in ("train", "validation", "test"):
        items[split] = list(_pg19_objects(split, cache, {"timeout": 90}))
        if not items[split]:
            raise ValueError(f"Empty official PG19 {split} listing")
        print(f"PG19 {split}: {len(items[split])} official books listed", flush=True)
    metadata = {
        "bucket": "deepmind-gutenberg",
        "url": "https://github.com/google-deepmind/pg19",
        "resolved_revision": "Object generations, sizes, MD5 and SHA256 pinned per selected book",
        "candidate_counts": {split: len(values) for split, values in items.items()},
        "listing_sha256": {path.name: file_sha(path) for path in sorted(cache.glob("*-listing-*.json"))},
    }
    return items, metadata


def pg19_document(item, cache):
    identity = f"{item['name']}@{item['generation']}"
    key = sha(identity.encode()) + ".txt"
    path = cache / key
    url = (
        "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o/"
        + quote(item["name"], safe="")
        + "?"
        + urlencode({"alt": "media", "generation": item["generation"]})
    )
    raw = path.read_bytes() if path.exists() else _read_url(url, 90)
    if len(raw) != int(item["size"]):
        raise ValueError(f"PG19 object size mismatch: {identity}")
    if base64.b64encode(hashlib.md5(raw).digest()).decode() != item["md5Hash"]:
        raise ValueError(f"PG19 object MD5 mismatch: {identity}")
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)
    return {
        "id": item["name"],
        "text": raw.decode("utf-8"),
        "source_split": item["name"].split("/")[0],
        "source_revision": item["generation"],
        "url": url,
        "md5_base64": item["md5Hash"],
        "raw_sha256": sha(raw),
        "raw_bytes": len(raw),
        "source_cache": str(path.relative_to(ROOT)),
    }


def ordered_documents(dataset, split, source, cache, seed, excluded_ids, seen_ids):
    if dataset == "wikitext2":
        candidates = sorted(source[POLICY[split]], key=lambda row: order_key(seed, dataset, split, row["id"]))
        yield from (row for row in candidates if row["id"] not in excluded_ids and row["id"] not in seen_ids)
        return
    candidates = sorted(source[POLICY[split]], key=lambda row: order_key(seed, dataset, split, row["name"]))
    candidates = [
        row for row in candidates if row["name"] not in excluded_ids and row["name"] not in seen_ids
    ]
    with ThreadPoolExecutor(max_workers=4) as executor:
        # A bounded prefetch avoids downloading a complete corpus when only a
        # small document-diverse sample is needed. Yield order is deterministic.
        for start in range(0, len(candidates), 4):
            yield from executor.map(lambda item: pg19_document(item, cache), candidates[start : start + 4])


def select_split(
    documents,
    tokenizer,
    dataset,
    split,
    count,
    seq_len,
    cap,
    seed,
    excluded_ids,
    excluded_hashes,
    seen_ids,
    seen_hashes,
):
    values, records, row_records, skipped = [], [], [], []
    for document in documents:
        digest = normalized_sha(document["text"])
        raw_digest = document.get("raw_sha256", sha(document["text"].encode()))
        if (
            document["id"] in excluded_ids
            or digest in excluded_hashes
            or raw_digest in excluded_hashes
            or document["id"] in seen_ids
            or digest in seen_hashes
            or raw_digest in seen_hashes
        ):
            skipped.append({"id": document["id"], "sha256": digest, "reason": "old or new document overlap"})
            continue
        tokens = tokenizer.encode(document["text"], add_special_tokens=False)
        # No EOS is appended. Every position, including the final target, comes
        # from real source text rather than an artificial boundary token.
        full_blocks = max(0, (len(tokens) - 1) // seq_len)
        take = min(cap, count - len(values), full_blocks)
        if not take:
            skipped.append({"id": document["id"], "sha256": digest, "reason": "shorter than one full block"})
            continue
        block_indices = sorted(
            sorted(
                range(full_blocks),
                key=lambda index: order_key(seed, dataset, split, document["id"], "block", index),
            )[:take]
        )
        record = {key: value for key, value in document.items() if key != "text"}
        record.update(
            sha256=digest,
            token_count=len(tokens),
            blocks=take,
            full_token_sha256=tensor_hash(torch.tensor(tokens, dtype=torch.long)),
            first_selected_token=block_indices[0] * seq_len,
            selected_token_offsets=[index * seq_len for index in block_indices],
            row_indices=list(range(len(values), len(values) + take)),
        )
        records.append(record)
        seen_ids.add(document["id"])
        seen_hashes.update((digest, raw_digest))
        for block_index in block_indices:
            offset = block_index * seq_len
            row = torch.tensor(tokens[offset : offset + seq_len + 1], dtype=torch.long)
            row_records.append(
                {
                    "row_index": len(values),
                    "document_id": document["id"],
                    "document_sha256": digest,
                    "token_offset": offset,
                    "input_token_range": [offset, offset + seq_len],
                    "target_token_range": [offset + 1, offset + seq_len + 1],
                    "tensor_sha256": tensor_hash(row),
                }
            )
            values.append(row)
        print(f"{dataset}/{split}: {len(values)}/{count} blocks, {len(records)} documents", flush=True)
        if len(values) == count:
            break
    if len(values) != count:
        raise ValueError(f"Not enough independent {dataset}/{split} data: {len(values)}/{count} blocks")
    return torch.stack(values), {
        "source_split": POLICY[split],
        "documents": records,
        "rows": row_records,
        "max_blocks_per_document": cap,
        "document_count": len(records),
        "skipped_documents": skipped,
    }


def verify_prepared(directory, tokenizer=None):
    """Strictly load all four frozen splits and check data/provenance invariants."""
    directory = Path(directory)
    manifest = json.loads((directory / "data_manifest.json").read_text())
    assert manifest["schema_version"] == 2 and manifest["split_policy"] == POLICY
    assert manifest["status"] == "frozen" and manifest["seq_len"] == 512
    assert manifest["block_length"] == 513 and manifest["block_stride"] == 512
    assert manifest["padding"] is False and manifest["add_eos"] is False
    if tokenizer is not None:
        assert (
            manifest["tokenizer"]["fingerprint_sha256"]
            == _tokenizer_metadata(tokenizer)["fingerprint_sha256"]
        )
    excluded_ids, excluded_hashes = exclusion_sets(old_exclusions(), manifest["dataset"])
    if exclusion_sets(manifest["old_exclusions"], manifest["dataset"]) != (excluded_ids, excluded_hashes):
        raise ValueError("Document exclusions changed since data preparation")
    seen_ids, seen_hashes, seen_rows, seen_targets = set(), set(), set(), set()
    data = {}
    for split, source_split in POLICY.items():
        metadata = manifest["splits"][split]
        assert metadata["artifact"] == f"{split}.pt" and metadata["source_split"] == source_split
        path = directory / metadata["artifact"]
        values = torch.load(path, weights_only=True, map_location="cpu")
        assert values.dtype == torch.long and tuple(values.shape) == (COUNTS[split], 513)
        assert metadata["shape"] == list(values.shape) and metadata["samples"] == COUNTS[split]
        assert metadata["input_tokens"] == metadata["evaluated_tokens"] == COUNTS[split] * 512
        assert (
            tensor_hash(values) == metadata["tensor_sha256"] and file_sha(path) == metadata["artifact_sha256"]
        )
        assert tensor_hash(values[:, :-1]) == metadata["input_tensor_sha256"]
        assert tensor_hash(values[:, 1:]) == metadata["target_tensor_sha256"]
        assert values.min() >= 0 and values.max() < manifest["tokenizer"]["vocab_size"]
        by_id = {}
        for document in metadata["documents"]:
            assert document["id"] not in excluded_ids | seen_ids
            assert document["sha256"] not in excluded_hashes | seen_hashes
            assert document["raw_sha256"] not in excluded_hashes | seen_hashes
            assert document["source_split"] == source_split
            assert 0 < document["blocks"] <= CAPS[split]
            assert len(document["selected_token_offsets"]) == document["blocks"]
            assert len(set(document["selected_token_offsets"])) == document["blocks"]
            assert all(
                offset % 512 == 0 and offset + 513 <= document["token_count"]
                for offset in document["selected_token_offsets"]
            )
            seen_ids.add(document["id"])
            seen_hashes.update((document["sha256"], document["raw_sha256"]))
            by_id[document["id"]] = document
        assert len(by_id) == metadata["document_count"] == len(metadata["documents"])
        assert len(metadata["rows"]) == len(values)
        assert sum(document["blocks"] for document in by_id.values()) == len(values)
        for index, row in enumerate(metadata["rows"]):
            assert row["row_index"] == index
            document = by_id[row["document_id"]]
            assert row["document_sha256"] == document["sha256"]
            assert (
                index in document["row_indices"] and row["token_offset"] in document["selected_token_offsets"]
            )
            assert row["input_token_range"] == [row["token_offset"], row["token_offset"] + 512]
            assert row["target_token_range"] == [row["token_offset"] + 1, row["token_offset"] + 513]
            digest = tensor_hash(values[index])
            assert row["tensor_sha256"] == digest and digest not in seen_rows
            seen_rows.add(digest)
            target_key = (document["sha256"], row["token_offset"])
            assert target_key not in seen_targets
            seen_targets.add(target_key)
        data[split] = values
    return data, manifest


def verify_source_tokens(directory, tokenizer):
    """Independently retokenize pinned source text and validate every saved row."""
    directory = Path(directory)
    data, manifest = verify_prepared(directory, tokenizer)
    wiki_sources = {}
    if manifest["dataset"] == "wikitext2":
        cache = directory.parent / "source_cache/wikitext2"
        for split in ("train", "validation", "test"):
            path = cache / f"{split}-articles.jsonl"
            assert file_sha(path) == manifest["source"]["article_cache_sha256"][split]
            for line in path.read_text().splitlines():
                record = json.loads(line)
                wiki_sources[(split, record["id"])] = record["text"]
    checked_documents = checked_rows = 0
    for split, metadata in manifest["splits"].items():
        for document in metadata["documents"]:
            if manifest["dataset"] == "wikitext2":
                text = wiki_sources[(document["source_split"], document["id"])]
                raw = text.encode("utf-8")
            else:
                path = (ROOT / document["source_cache"]).resolve()
                assert path.is_relative_to((directory.parent / "source_cache").resolve())
                raw = path.read_bytes()
                text = raw.decode("utf-8")
                assert base64.b64encode(hashlib.md5(raw).digest()).decode() == document["md5_base64"]
                assert len(raw) == document["raw_bytes"]
            assert sha(raw) == document["raw_sha256"] and normalized_sha(text) == document["sha256"]
            tokens = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
            assert (
                len(tokens) == document["token_count"]
                and tensor_hash(tokens) == document["full_token_sha256"]
            )
            for row_index, offset in zip(document["row_indices"], document["selected_token_offsets"]):
                assert torch.equal(tokens[offset : offset + 513], data[split][row_index])
                checked_rows += 1
            checked_documents += 1
    verification = {
        "status": "passed",
        "source_documents_retokenized": checked_documents,
        "source_rows_reconstructed_exactly": checked_rows,
        "manifest_sha256": file_sha(directory / "data_manifest.json"),
        "language_model_loaded": False,
        "test_loss_computed": False,
    }
    _write_json(directory / "source_verification.json", verification)
    return verification


def prepare(dataset, tokenizer, output_root, exclusions, seed):
    destination = output_root / dataset
    if (destination / "data_manifest.json").exists():
        verify_prepared(destination, tokenizer)
        print(f"{dataset}: existing frozen data verified; no overwrite", flush=True)
        return
    source_cache = output_root / "source_cache" / dataset
    if dataset == "wikitext2":
        source, source_metadata = wiki_documents(source_cache)
    else:
        source, source_metadata = pg19_items(source_cache)
    excluded_ids, excluded_hashes = exclusion_sets(exclusions, dataset)
    seen_ids, seen_hashes = set(), set()
    blocks, metadata = {}, {}
    for split in POLICY:
        documents = ordered_documents(dataset, split, source, source_cache, seed, excluded_ids, seen_ids)
        blocks[split], metadata[split] = select_split(
            documents,
            tokenizer,
            dataset,
            split,
            COUNTS[split],
            512,
            CAPS[split],
            seed,
            excluded_ids,
            excluded_hashes,
            seen_ids,
            seen_hashes,
        )
        documents.close()
    manifest = {
        "schema_version": 2,
        "status": "frozen",
        "dataset": dataset,
        "seed": seed,
        "seq_len": 512,
        "block_length": 513,
        "block_stride": 512,
        "padding": False,
        "add_eos": False,
        "split_policy": POLICY,
        "document_boundaries": "never crossed",
        "old_exclusions": exclusions,
        "sampling": "SHA256(seed,dataset,logical split,document ID) ordering; deterministic SHA256-ranked disjoint 512-stride blocks within each document; at most2 blocks per document and1 for search",
        "target_alignment": "model(input_ids=rows[:,:-1], use_cache=False) logits scored against rows[:,1:]",
        "overlap_checks": "All four new splits pairwise document-disjoint by IDs, normalized/raw whole-document SHA256; previously sampled documents excluded by IDs and normalized/raw SHA256",
        "test_policy": "No language model loaded, no losses/PPL computed. Test tensor is frozen for one evaluation after algorithm, hyperparameters and final configurations are fixed.",
        "tokenizer": {
            **_tokenizer_metadata(tokenizer),
            "repository": "meta-llama/Llama-2-7b-hf",
            "revision": MODEL_REVISION,
        },
        "source": source_metadata,
        "splits": metadata,
    }
    destination.mkdir(parents=True, exist_ok=True)
    for split, values in blocks.items():
        path = destination / f"{split}.pt"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing data tensor: {path}")
        torch.save(values, path)
        metadata[split].update(
            artifact=path.name,
            samples=len(values),
            shape=list(values.shape),
            input_tokens=len(values) * 512,
            evaluated_tokens=len(values) * 512,
            tensor_sha256=tensor_hash(values),
            artifact_sha256=file_sha(path),
            input_tensor_sha256=tensor_hash(values[:, :-1]),
            target_tensor_sha256=tensor_hash(values[:, 1:]),
        )
    _write_json(destination / "data_manifest.json", manifest)
    loaded, _ = verify_prepared(destination, tokenizer)
    assert all(torch.equal(blocks[split], loaded[split]) for split in POLICY)
    verification = {
        "status": "passed",
        "manifest_sha256": file_sha(destination / "data_manifest.json"),
        "old_documents_excluded": len(excluded_ids),
        "new_split_documents": {split: metadata[split]["document_count"] for split in POLICY},
        "new_split_input_tokens": {split: len(values) * 512 for split, values in blocks.items()},
        "new_split_target_tokens": {split: len(values) * 512 for split, values in blocks.items()},
        "pairwise_document_disjoint": True,
        "old_new_document_disjoint": True,
        "all_tensor_input_target_hashes_verified": True,
        "tokenizer_fingerprint_verified": True,
        "language_model_loaded": False,
        "test_loss_computed": False,
    }
    _write_json(destination / "verification.json", verification)
    print(json.dumps({"dataset": dataset, **verification}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["wikitext2", "pg19"], default=["wikitext2", "pg19"])
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/ca_mpq_v2")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--verify-source-tokens",
        action="store_true",
        help="Retokenize selected source documents and exactly reconstruct every saved row",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT / "models/llama2-7b"), local_files_only=True, trust_remote_code=False
    )
    tokenizer.model_max_length = 1_000_000_000
    exclusions = old_exclusions()
    for dataset in args.datasets:
        if args.verify_only:
            _, manifest = verify_prepared(args.output_root / dataset, tokenizer)
            print(
                json.dumps(
                    {
                        "dataset": dataset,
                        "verified": True,
                        "document_counts": {
                            split: metadata["document_count"]
                            for split, metadata in manifest["splits"].items()
                        },
                    }
                )
            )
        else:
            prepare(dataset, tokenizer, args.output_root, exclusions, args.seed)
        if args.verify_source_tokens:
            print(
                json.dumps(
                    {"dataset": dataset, **verify_source_tokens(args.output_root / dataset, tokenizer)}
                )
            )


if __name__ == "__main__":
    main()
