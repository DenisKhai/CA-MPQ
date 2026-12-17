"""Teacher-forced evaluation with exact target counts and on-disk logits."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Evaluation:
    loss: float
    perplexity: float
    tokens: int
    seconds: float
    tokens_per_second: float
    peak_vram_bytes: int | None
    logits_path: str | None = None

    def to_dict(self):
        return asdict(self)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Evaluator:
    """One call is one full dataset sweep; forward_batches counted separately.

    Timing excludes logit I/O and loss computation; includes host->device inputs
    and model forward. It measures teacher-forced throughput, NOT generation.
    """

    def __init__(self, model, batch_size=1):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.model = model.eval()
        self.batch_size = batch_size
        self.sweeps = 0
        self.forward_batches = 0

    @torch.inference_mode()
    def evaluate(self, blocks, logits_path=None):
        if blocks.ndim != 2 or blocks.shape[1] < 2 or len(blocks) == 0:
            raise ValueError("Expected nonempty [examples, context+1] token blocks")
        if blocks.dtype not in (torch.int32, torch.int64):
            raise ValueError("Token blocks must have int32 or int64 dtype")
        self.model.eval()
        device = next(self.model.parameters()).device
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        self.sweeps += 1
        total_loss, seconds, count, mapped = 0.0, 0.0, 0, None
        if logits_path:
            logits_path = str(Path(logits_path).resolve())
            Path(logits_path).parent.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(blocks), self.batch_size):
            batch = blocks[start : start + self.batch_size]
            begin = time.perf_counter()
            inputs = batch[:, :-1].to(device=device, dtype=torch.long)
            out = self.model(input_ids=inputs, use_cache=False)
            logits = out.logits
            if logits.ndim != 3 or logits.shape[:2] != inputs.shape or logits.shape[-1] < 1:
                raise ValueError("Model logits must have shape [batch, context, vocabulary]")
            if cuda:
                torch.cuda.synchronize(device)
            seconds += time.perf_counter() - begin
            targets = batch[:, 1:].to(device=device, dtype=torch.long).reshape(-1)
            flat = logits.reshape(-1, logits.shape[-1]).float()
            batch_loss = F.cross_entropy(flat, targets, reduction="sum").double().item()
            if not math.isfinite(batch_loss):
                raise ValueError("Model produced a nonfinite evaluation loss")
            total_loss += batch_loss
            n = targets.numel()
            if logits_path:
                if mapped is None:
                    mapped = np.lib.format.open_memmap(
                        logits_path,
                        mode="w+",
                        dtype=np.float32,
                        shape=(len(blocks) * (blocks.shape[1] - 1), flat.shape[-1]),
                    )
                mapped[count : count + n] = flat.cpu().numpy()
            count += n
            self.forward_batches += 1
        if mapped is not None:
            mapped.flush()
            del mapped
        loss = total_loss / count
        result = Evaluation(
            loss,
            math.exp(loss) if loss < 700 else float("inf"),
            count,
            seconds,
            count / max(seconds, 1e-12),
            torch.cuda.max_memory_allocated(device) if cuda else None,
            logits_path,
        )
        if logits_path:
            Path(logits_path + ".json").write_text(
                json.dumps(
                    {
                        **result.to_dict(),
                        "input_sha256": tensor_hash(blocks),
                        "dtype": "float32",
                        "target_alignment": "logits(input_ids[:, :-1]) -> input_ids[:, 1:]",
                    },
                    indent=2,
                )
            )
        return result


def resident_parameter_bytes(model):
    return sum(t.numel() * t.element_size() for t in model.parameters())
