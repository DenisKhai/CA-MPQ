"""Reproducible, document-disjoint language-model evaluation data.

Every returned row contains ``seq_len + 1`` real tokens.  Feed ``row[:-1]``
to the model and score ``row[1:]``.  Blocks share one boundary token, so no
target is scored twice; contexts restart at block and document boundaries.
No padding, cross-document concatenation, or train/test reshuffling is used.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import torch

from .artifacts import write_json as _write_json

SPLITS = {"calibration": "train", "validation": "validation", "test": "test"}
WIKITEXT_REPO = "Salesforce/wikitext"
PG19_BUCKET = "deepmind-gutenberg"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tensor_hash(tensor: torch.Tensor) -> str:
    # Pin byte order for hashes shared between machines.
    return _sha256(tensor.detach().cpu().numpy().astype("<i8").tobytes())


def _tokenizer_metadata(tokenizer: Any) -> dict:
    special_ids = {
        name: getattr(tokenizer, name, None) for name in ("bos_token_id", "eos_token_id", "pad_token_id")
    }
    vocabulary = (
        tokenizer.get_vocab()
        if hasattr(tokenizer, "get_vocab")
        else {
            "implementation": type(tokenizer).__name__,
            "vocab_size": getattr(tokenizer, "vocab_size", None),
        }
    )
    fingerprint = _sha256(
        json.dumps(
            {"vocabulary": vocabulary, "special_ids": special_ids}, sort_keys=True, ensure_ascii=False
        ).encode("utf-8")
    )
    return {
        "name": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "vocab_size": getattr(tokenizer, "vocab_size", None),
        "fingerprint_sha256": fingerprint,
        "special_ids": special_ids,
    }


def _sample_count(config: dict, split: str) -> int:
    samples = config.get("samples", config.get("num_samples", 8))
    if isinstance(samples, dict):
        value = samples.get(split, samples.get(SPLITS[split], 8))
    else:
        value = samples
    value = config.get(f"{split}_samples", value)
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{split}_samples must be a positive integer")
    return int(value)


def _skip_count(config: dict, split: str) -> int:
    value = config.get("skip_blocks", 0)
    if isinstance(value, dict):
        value = value.get(split, value.get(SPLITS[split], 0))
    if isinstance(value, bool) or int(value) != value or int(value) < 0:
        raise ValueError(f"skip_blocks for {split} must be a non-negative integer")
    return int(value)


def _text_excerpt(tokenizer: Any, tokens: list[int], original_text: str = "") -> tuple[str, str]:
    if hasattr(tokenizer, "decode"):
        return tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ), "decoded selected tokens"
    return original_text, "whole source document (tokenizer has no decode)"


def _encode(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        tokens = tokenizer.encode(text, add_special_tokens=False)
    else:
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.flatten().tolist()
    return [int(token) for token in tokens]


def token_blocks(tokens: Iterable[int], seq_len: int, max_samples: int | None = None) -> torch.Tensor:
    """Split one document without duplicate target positions or padding."""
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    values = list(tokens)
    count = max(0, (len(values) - 1) // seq_len)
    if max_samples is not None:
        count = min(count, max_samples)
    if not count:
        return torch.empty((0, seq_len + 1), dtype=torch.long)
    return torch.tensor(
        [values[start : start + seq_len + 1] for start in range(0, count * seq_len, seq_len)],
        dtype=torch.long,
    )


def synthetic_tokens(count: int, length: int, vocab_size: int, seed: int) -> torch.Tensor:
    """A small stochastic counting grammar used only for offline smoke tests.

    Values 0/1/2 are reserved. Each next token follows a counting transition
    with probability 0.7 and otherwise restarts at a uniformly sampled token.
    The generator is local and does not change PyTorch's global random state.
    """
    if count < 1 or length < 1 or vocab_size < 8:
        raise ValueError("Need count/length >= 1 and vocab_size >= 8")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    values = torch.randint(3, vocab_size, (count, length), generator=generator)
    restarts = torch.rand(count, length, generator=generator) < 0.3
    for column in range(1, length):
        successor = 3 + (values[:, column - 1] - 2) % (vocab_size - 3)
        values[:, column] = torch.where(restarts[:, column], values[:, column], successor)
    return values


def _synthetic_split(
    split: str,
    count: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    seen: dict[str, str],
    skip_blocks: int = 0,
) -> tuple[torch.Tensor, dict]:
    result: list[torch.Tensor] = []
    documents: list[dict] = []
    attempt = 0
    skipped = 0
    local_seen: set[str] = set()
    while len(result) < count:
        # Reject identical synthetic documents rather than assuming different
        # RNG seeds guarantee separation for a small vocabulary.
        row = synthetic_tokens(1, seq_len + 1, vocab_size, seed + attempt * 1009)[0]
        digest = _tensor_hash(row)
        attempt += 1
        if attempt > 100 * (count + skip_blocks):
            raise ValueError(
                "Cannot construct enough distinct synthetic documents; increase seq_len/vocab_size"
            )
        if digest in seen or digest in local_seen:
            continue
        local_seen.add(digest)
        if skipped < skip_blocks:
            skipped += 1
            continue
        seen[digest] = split
        documents.append(
            {
                "id": f"synthetic:{split}:{skip_blocks + len(result)}",
                "sha256": digest,
                "token_count": seq_len + 1,
                "blocks": 1,
            }
        )
        result.append(row)
    return torch.stack(result), {
        "documents": documents,
        "seed": seed,
        "source_split": SPLITS[split],
        "source_revision": "counting-grammar-v1",
    }


def _local_documents(config: dict, source_split: str) -> Iterator[dict]:
    root = Path(config.get("path", config.get("data_dir", "data/local"))).expanduser()
    files = config.get("files", {})
    file_path = Path(files.get(source_split, root / f"{source_split}.txt")).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Missing local {source_split} split: {file_path}. Supply separate train.txt, validation.txt, test.txt."
        )
    raw = file_path.read_bytes()
    text = raw.decode("utf-8")
    separator = config.get("document_separator", "\f")
    if not separator:
        raise ValueError("document_separator cannot be empty")
    for index, document in enumerate(text.split(separator)):
        if document.strip():
            yield {
                "id": f"{file_path}#{index}",
                "text": document,
                "source_revision": _sha256(raw),
                "path": str(file_path),
            }


def _wikitext_articles(rows: Iterable[dict]) -> Iterator[dict]:
    """Reassemble WikiText rows into articles, not individual short lines."""
    current: list[str] = []
    title = "preamble"
    index = 0
    for row in rows:
        line = str(row["text"])
        stripped = line.strip()
        heading = bool(re.fullmatch(r"= [^=].*? =", stripped)) and not stripped.startswith("= =")
        if heading and current:
            text = "".join(current)
            if text.strip():
                yield {"id": f"article:{index}:{title}", "text": text}
                index += 1
            current = []
        if heading:
            title = stripped
        current.append(line if line.endswith("\n") else line + "\n")
    if current and "".join(current).strip():
        yield {"id": f"article:{index}:{title}", "text": "".join(current)}


def _wikitext_sources(config: dict, cache_dir: Path) -> tuple[dict[str, Iterable[dict]], dict]:
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as error:
        raise RuntimeError("Install the dataset dependencies with pip install -e .") from error
    repo = config.get("repo", WIKITEXT_REPO)
    requested_revision = config.get("revision", "main")
    if re.fullmatch(r"[0-9a-f]{40}", requested_revision):
        revision = requested_revision
    else:
        # Resolve floating branches before opening each split: all three must
        # come from the same immutable dataset revision.
        revision = HfApi().dataset_info(repo, revision=requested_revision).sha
    sources: dict[str, Iterable[dict]] = {}
    for name in SPLITS.values():
        rows = load_dataset(
            repo,
            config.get("subset", "wikitext-2-raw-v1"),
            split=name,
            revision=revision,
            streaming=bool(config.get("streaming", True)),
            cache_dir=str(cache_dir),
        )
        sources[name] = _wikitext_articles(rows)
    return sources, {
        "repository": repo,
        "subset": config.get("subset", "wikitext-2-raw-v1"),
        "requested_revision": requested_revision,
        "resolved_revision": revision,
        "streaming": bool(config.get("streaming", True)),
        "url": f"https://huggingface.co/datasets/{repo}/tree/{revision}",
    }


def _read_url(url: str, timeout: float = 60) -> bytes:
    request = Request(url, headers={"User-Agent": "adaptive-quant/0.1"})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def _pg19_objects(source_split: str, cache_dir: Path, config: dict) -> Iterator[dict]:
    """List official objects lazily; no 10 GB train archive is downloaded."""
    page_token = ""
    while True:
        params = {
            "prefix": f"{source_split}/",
            "maxResults": 1000,
            "fields": "items(name,generation,size,md5Hash),nextPageToken",
        }
        if page_token:
            params["pageToken"] = page_token
        key = _sha256(page_token.encode())[:16]
        listing_path = cache_dir / f"{source_split}-listing-{key}.json"
        if listing_path.is_file() and not config.get("refresh_source", False):
            listing = json.loads(listing_path.read_text(encoding="utf-8"))
        else:
            url = f"https://storage.googleapis.com/storage/v1/b/{PG19_BUCKET}/o?{urlencode(params)}"
            listing = json.loads(_read_url(url, float(config.get("timeout", 60))))
            _write_json(listing_path, listing)
        for item in listing.get("items", []):
            if item["name"].startswith(f"{source_split}/") and item["name"].endswith(".txt"):
                yield item
        page_token = listing.get("nextPageToken", "")
        if not page_token:
            break


def _pg19_documents(config: dict, source_split: str, cache_dir: Path) -> Iterator[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(_pg19_objects(source_split, cache_dir, config)):
        limit = config.get("max_documents")
        if limit is not None and index >= int(limit):
            break
        name, generation = item["name"], item.get("generation")
        identity = f"{name}@{generation}"
        cached_path = cache_dir / f"{_sha256(identity.encode())}.txt"
        params = {"alt": "media"}
        if generation:
            params["generation"] = generation
        url = f"https://storage.googleapis.com/storage/v1/b/{PG19_BUCKET}/o/{quote(name, safe='')}?{urlencode(params)}"
        raw = (
            cached_path.read_bytes()
            if cached_path.is_file()
            else _read_url(url, float(config.get("timeout", 60)))
        )
        expected_md5 = item.get("md5Hash")
        if expected_md5 and base64.b64encode(hashlib.md5(raw).digest()).decode() != expected_md5:
            raise ValueError(f"PG19 checksum mismatch for {identity}; remove {cached_path} and retry")
        if "size" in item and len(raw) != int(item["size"]):
            raise ValueError(f"PG19 size mismatch for {identity}")
        if not cached_path.is_file():
            temporary = cached_path.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(cached_path)
        yield {
            "id": name,
            "text": raw.decode("utf-8"),
            "source_revision": generation,
            "url": url,
            "md5_base64": expected_md5,
            "raw_sha256": _sha256(raw),
        }


def _text_split(
    documents: Iterable[dict],
    tokenizer: Any,
    split: str,
    count: int,
    seq_len: int,
    seen: dict[str, str],
    add_eos: bool,
    skip_blocks: int = 0,
) -> tuple[torch.Tensor, dict, str]:
    blocks: list[torch.Tensor] = []
    records: list[dict] = []
    source_tokens = 0
    skip_remaining = skip_blocks
    text_excerpts: list[str] = []
    text_protocols: set[str] = set()
    for document in documents:
        text = document["text"]
        # Strip surrounding whitespace and normalize newline spelling for the
        # overlap check; retain the exact raw digest separately for provenance.
        digest = _sha256(text.replace("\r\n", "\n").strip().encode("utf-8"))
        if digest in seen and seen[digest] != split:
            raise ValueError(f"Document overlap between {seen[digest]} and {split}: {document['id']}")
        if digest in seen:
            continue
        seen[digest] = split
        tokens = _encode(tokenizer, text)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if add_eos and eos_id is not None:
            tokens.append(int(eos_id))
        source_tokens += len(tokens)
        skip_here = min(skip_remaining, max(0, (len(tokens) - 1) // seq_len))
        skip_remaining -= skip_here
        start = skip_here * seq_len
        selected = token_blocks(tokens[start:], seq_len, count - len(blocks))
        record = {key: value for key, value in document.items() if key != "text"}
        record.update(
            sha256=digest,
            token_count=len(tokens),
            blocks=len(selected),
            blocks_skipped=skip_here,
            first_selected_token=start if len(selected) else None,
        )
        records.append(record)
        if len(selected):
            excerpt, protocol = _text_excerpt(
                tokenizer, tokens[start : start + len(selected) * seq_len + 1], text
            )
            text_excerpts.append(excerpt)
            text_protocols.add(protocol)
        blocks.extend(selected.unbind())
        if len(blocks) == count:
            break
    if len(blocks) < count:
        raise ValueError(
            f"{split}: requested {count} full blocks of {seq_len} targets, found {len(blocks)}. "
            "Provide more documents, reduce samples/seq_len, or increase max_documents."
        )
    return (
        torch.stack(blocks),
        {
            "source_split": SPLITS[split],
            "documents": records,
            "source_token_count": source_tokens,
            "text_artifact_protocol": sorted(text_protocols),
        },
        "\n\n".join(text_excerpts) + "\n",
    )


def _load_prepared(config: dict, dataset_config: dict, tokenizer: Any, output_dir: Path) -> dict:
    """Verify all source artifacts before selecting an offline subset.

    Hashes detect corruption relative to the manifest; they do not authenticate
    a manifest obtained from an untrusted source. Only tensor-only torch files
    are accepted, and manifest paths cannot point outside the prepared folder.
    """
    prepared_dir = Path(dataset_config["prepared_dir"]).expanduser().resolve()
    manifest_path = prepared_dir / "data_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported prepared data manifest schema")
    seq_len = manifest.get("seq_len")
    if not isinstance(seq_len, int) or isinstance(seq_len, bool) or seq_len < 1:
        raise ValueError("Invalid prepared seq_len")
    requested_seq_len = dataset_config.get(
        "seq_len", config.get("seq_len", config.get("sequence_length", seq_len))
    )
    if int(requested_seq_len) != seq_len:
        raise ValueError(f"Prepared seq_len {seq_len} does not match requested seq_len {requested_seq_len}")
    if (
        manifest.get("block_length") != seq_len + 1
        or manifest.get("block_stride") != seq_len
        or manifest.get("padding") is not False
        or manifest.get("split_policy") != SPLITS
    ):
        raise ValueError("Prepared data has an incompatible block/padding/split protocol")
    requested_name = dataset_config.get("name", manifest["dataset"]).lower().replace("-", "")
    if requested_name not in {manifest["dataset"], "prepared"}:
        raise ValueError("Prepared dataset name does not match requested dataset")
    actual_tokenizer = _tokenizer_metadata(tokenizer)
    recorded_tokenizer = manifest.get("tokenizer", {})
    fingerprint = recorded_tokenizer.get("fingerprint_sha256")
    if fingerprint:
        if fingerprint != actual_tokenizer["fingerprint_sha256"]:
            raise ValueError("Prepared tokenizer fingerprint does not match the loaded tokenizer")
    elif any(recorded_tokenizer.get(key) != actual_tokenizer.get(key) for key in ("name", "vocab_size")):
        raise ValueError("Prepared tokenizer name/vocabulary does not match the loaded tokenizer")

    tensors: dict[str, torch.Tensor] = {}
    texts: dict[str, str] = {}
    document_splits: dict[str, str] = {}
    block_splits: dict[str, str] = {}
    for split, source_split in SPLITS.items():
        metadata = manifest.get("splits", {}).get(split)
        if not isinstance(metadata, dict) or metadata.get("source_split") != source_split:
            raise ValueError(f"Missing or incorrect source split metadata for {split}")
        if metadata.get("artifact") != f"{split}.pt" or metadata.get("text_artifact") != f"{split}.txt":
            raise ValueError(f"Invalid prepared artifact path for {split}")
        values = torch.load(prepared_dir / f"{split}.pt", map_location="cpu", weights_only=True)
        if (
            not isinstance(values, torch.Tensor)
            or values.dtype != torch.long
            or values.ndim != 2
            or values.shape[1] != seq_len + 1
            or not values.shape[0]
        ):
            raise ValueError(f"Invalid prepared tensor shape/dtype for {split}")
        if (
            metadata.get("shape") != list(values.shape)
            or metadata.get("samples") != len(values)
            or metadata.get("evaluated_tokens") != len(values) * seq_len
        ):
            raise ValueError(f"Prepared tensor counts do not match manifest for {split}")
        if _tensor_hash(values) != metadata.get("tensor_sha256"):
            raise ValueError(f"Prepared tensor SHA256 mismatch for {split}")
        vocabulary_limit = (
            len(tokenizer) if hasattr(tokenizer, "__len__") else getattr(tokenizer, "vocab_size", None)
        )
        if bool(torch.any(values < 0)) or (
            vocabulary_limit is not None and bool(torch.any(values >= vocabulary_limit))
        ):
            raise ValueError(f"Prepared token IDs are outside tokenizer vocabulary for {split}")
        documents = metadata.get("documents")
        if not isinstance(documents, list) or not documents:
            raise ValueError(f"Prepared manifest must record document provenance for {split}")
        block_count = 0
        for document in documents:
            digest = document.get("sha256")
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"Invalid document SHA256 in {split}")
            if digest in document_splits and document_splits[digest] != split:
                raise ValueError(f"Prepared document overlap between {document_splits[digest]} and {split}")
            document_splits[digest] = split
            blocks = document.get("blocks")
            if not isinstance(blocks, int) or isinstance(blocks, bool) or blocks < 0:
                raise ValueError(f"Invalid document block count in {split}")
            block_count += blocks
        if block_count != len(values):
            raise ValueError(f"Document block counts do not match prepared tensor for {split}")
        for row in values:
            digest = _tensor_hash(row)
            if digest in block_splits and block_splits[digest] != split:
                raise ValueError(f"Prepared token-block overlap between {block_splits[digest]} and {split}")
            block_splits[digest] = split
        raw_text = (prepared_dir / f"{split}.txt").read_bytes()
        if _sha256(raw_text) != metadata.get("text_sha256"):
            raise ValueError(f"Prepared text SHA256 mismatch for {split}")
        texts[split] = raw_text.decode("utf-8")
        tensors[split] = values

    result: dict[str, Any] = {}
    selected_texts: dict[str, str] = {}
    selected_manifest = copy.deepcopy(manifest)
    selected_manifest["prepared_from"] = {
        "directory": str(prepared_dir),
        "manifest_sha256": _sha256(manifest_bytes),
        "verification": "tensor/text hashes, shape, dtype, token IDs, tokenizer, document/block split disjointness",
    }
    for split in SPLITS:
        source = tensors[split]
        start = _skip_count(dataset_config, split)
        explicit_count = any(key in dataset_config for key in ("samples", "num_samples", f"{split}_samples"))
        count = _sample_count(dataset_config, split) if explicit_count else len(source) - start
        if count < 1 or start + count > len(source):
            raise ValueError(
                f"Prepared {split} has {len(source)} blocks, cannot select [{start}:{start + count}]"
            )
        values = source[start : start + count].clone()
        metadata = selected_manifest["splits"][split]
        records: list[dict] = []
        excerpts: list[str] = []
        offset = 0
        for original_record in manifest["splits"][split]["documents"]:
            blocks = original_record["blocks"]
            begin, end = max(start, offset), min(start + count, offset + blocks)
            if begin < end:
                record = copy.deepcopy(original_record)
                record["blocks"] = end - begin
                record["blocks_skipped"] = int(record.get("blocks_skipped", 0)) + begin - offset
                if record.get("first_selected_token") is not None:
                    record["first_selected_token"] += (begin - offset) * seq_len
                rows = source[begin:end]
                # Consecutive rows within a real document share one context
                # token. Preserve each boundary token exactly once in text.
                token_span = torch.cat((rows[0], rows[1:, 1:].reshape(-1))).tolist()
                excerpts.append(_text_excerpt(tokenizer, token_span)[0])
                records.append(record)
            offset += blocks
        raw_text = texts[split] if start == 0 and count == len(source) else "\n\n".join(excerpts) + "\n"
        metadata.update(
            documents=records,
            samples=count,
            evaluated_tokens=count * seq_len,
            tensor_sha256=_tensor_hash(values),
            shape=list(values.shape),
            skip_blocks=int(metadata.get("skip_blocks", 0)) + start,
            prepared_offset_blocks=start,
            text_sha256=_sha256(raw_text.encode("utf-8")),
        )
        result[split], selected_texts[split] = values, raw_text
    # Never overwrite the source during a subset operation.
    if output_dir.resolve() == prepared_dir:
        raise ValueError("output_dir must differ from prepared_dir to preserve the verified source artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        torch.save(result[split], output_dir / f"{split}.pt")
        (output_dir / f"{split}.txt").write_text(selected_texts[split], encoding="utf-8")
    _write_json(output_dir / "data_manifest.json", selected_manifest)
    result["manifest"] = selected_manifest
    return result


def prepare_data(config: dict, tokenizer: Any, output_dir: str | Path) -> dict:
    """Prepare official or explicitly separated local splits and persist them.

    ``config['dataset']`` accepts name (synthetic/wikitext2/pg19/local),
    seq_len, samples (integer or per-split mapping), cache_dir, and source
    options. ``skip_blocks`` is an integer for all splits, or a mapping such
    as ``{'calibration': 16}`` for independent calibration windows in trials.
    ``prepared_dir`` loads and verifies previously prepared artifacts without
    network access; samples/skip_blocks then select windows within those files.
    Calibration always comes from train. Synthetic data is explicitly
    marked as an engineering demonstration, never a WikiText/PG19 result.
    """
    dataset_config = config.get("dataset", config)
    if isinstance(dataset_config, str):
        dataset_config = {"name": dataset_config}
    dataset_config = dict(dataset_config)
    if dataset_config.get("prepared_dir"):
        return _load_prepared(config, dataset_config, tokenizer, Path(output_dir))
    name = dataset_config.get("name", "synthetic").lower().replace("-", "")
    seq_len = int(dataset_config.get("seq_len", config.get("seq_len", config.get("sequence_length", 32))))
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    seed = int(dataset_config.get("seed", config.get("seed", 42)))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(dataset_config.get("cache_dir", output_dir / "source_cache"))
    counts = {split: _sample_count(dataset_config, split) for split in SPLITS}
    skipped = {split: _skip_count(dataset_config, split) for split in SPLITS}
    source_metadata: dict[str, Any]
    sources: dict[str, Iterable[dict]] = {}
    if name == "wikitext2":
        sources, source_metadata = _wikitext_sources(dataset_config, cache_dir / "wikitext2")
    elif name == "pg19":
        sources = {
            split: _pg19_documents(dataset_config, split, cache_dir / "pg19") for split in SPLITS.values()
        }
        source_metadata = {
            "bucket": PG19_BUCKET,
            "url": "https://github.com/google-deepmind/pg19",
            "resolved_revision": "object generations and raw hashes recorded per document",
            "sampling": "lexicographic official book order; prefix until sample cap",
        }
    elif name == "local":
        sources = {split: _local_documents(dataset_config, split) for split in SPLITS.values()}
        source_metadata = {
            "path": str(dataset_config.get("path", dataset_config.get("data_dir", "data/local"))),
            "resolved_revision": "SHA256 of source files recorded per document",
        }
    elif name == "synthetic":
        source_metadata = {
            "resolved_revision": "counting-grammar-v1",
            "synthetic": True,
            "warning": "Offline engineering demonstration; not a natural-language benchmark.",
        }
    else:
        raise ValueError(f"Unknown dataset {name!r}; use synthetic, wikitext2, pg19, or local")
    manifest = {
        "schema_version": 1,
        "dataset": name,
        "seed": seed,
        "seq_len": seq_len,
        "block_length": seq_len + 1,
        "block_stride": seq_len,
        "padding": False,
        "document_boundaries": "never crossed",
        "split_policy": SPLITS,
        "overlap_check": "SHA256 of consumed whole documents, normalized outer whitespace/newlines",
        "sampling": "deterministic prefix of official split; contexts restart at each block",
        "perplexity_unit": "tokenizer token (not PG19 word-normalized benchmark perplexity)",
        "text_artifact_note": "Text files decode selected token spans and join documents with blank lines. "
        "Retokenization and llama.cpp context handling define a different PPL protocol; "
        "do not treat raw-text PPL as identical to this tensor evaluation.",
        "tokenizer": _tokenizer_metadata(tokenizer),
        "source": source_metadata,
        "splits": {},
    }
    result: dict[str, Any] = {}
    text_artifacts: dict[str, str] = {}
    seen: dict[str, str] = {}
    for index, (split, source_split) in enumerate(SPLITS.items()):
        if name == "synthetic":
            vocab_size = int(getattr(tokenizer, "vocab_size", dataset_config.get("vocab_size", 64)))
            values, metadata = _synthetic_split(
                split, counts[split], seq_len, vocab_size, seed + (index + 1) * 100003, seen, skipped[split]
            )
            raw_text = "\n\n".join(_text_excerpt(tokenizer, row.tolist())[0] for row in values) + "\n"
            metadata["text_artifact_protocol"] = [
                "synthetic token representation; not natural-language benchmark text"
            ]
        else:
            values, metadata, raw_text = _text_split(
                sources[source_split],
                tokenizer,
                split,
                counts[split],
                seq_len,
                seen,
                bool(dataset_config.get("add_eos", True)),
                skipped[split],
            )
        metadata.update(
            samples=len(values),
            evaluated_tokens=len(values) * seq_len,
            tensor_sha256=_tensor_hash(values),
            shape=list(values.shape),
            artifact=f"{split}.pt",
            skip_blocks=skipped[split],
            text_artifact=f"{split}.txt",
            text_sha256=_sha256(raw_text.encode("utf-8")),
        )
        manifest["splits"][split] = metadata
        result[split] = values
        text_artifacts[split] = raw_text
    # Write only after all split checks have succeeded, preventing a half-valid
    # dataset from being mistaken for completed preparation.
    for split in SPLITS:
        torch.save(result[split], output_dir / f"{split}.pt")
        (output_dir / f"{split}.txt").write_text(text_artifacts[split], encoding="utf-8")
    _write_json(output_dir / "data_manifest.json", manifest)
    result["manifest"] = manifest
    return result
