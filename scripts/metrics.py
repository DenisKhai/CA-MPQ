"""Shared validation and CSV layout for block-level language model measurements."""

import hashlib
import math
from pathlib import Path
from statistics import fmean


def check(condition, message):
    if not condition:
        raise ValueError(message)


def matches_source(root: Path, relative: str | Path, recorded: str) -> bool:
    """Require the exact file used when starting the run."""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return False
    return hashlib.sha256((root / path).read_bytes()).hexdigest() == recorded


def validate_metric(metric, blocks, label):
    losses = metric["block_losses"]
    check(len(losses) == blocks and all(map(math.isfinite, losses)), f"{label}: block losses")
    check(metric["tokens"] == blocks * 512, f"{label}: token count")
    check(abs(fmean(losses) - metric["loss"]) < 1e-10, f"{label}: mean NLL")
    check(abs(math.exp(metric["loss"]) - metric["perplexity"]) < 1e-9, f"{label}: PPL")


def quality_row(dataset, row):
    return {
        "dataset": dataset,
        "method": row["method"],
        "budget_ratio": row.get("budget_ratio"),
        "payload_bytes": row["payload_bytes"],
        "validation_nll": row["validation"]["loss"],
        "test_nll": row["test"]["loss"],
        "test_ppl": row["test"]["perplexity"],
    }
