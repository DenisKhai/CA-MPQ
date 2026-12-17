"""Stable compensation scoring and independent direct-vector MSE baseline."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr


@dataclass
class PairScore:
    proposed: float
    additive: float
    direct_vector: float
    predicted_nll: float
    mean_log_compensation: float

    def to_dict(self):
        return asdict(self)


def _array(value):
    if isinstance(value, (str, bytes, os.PathLike)):
        return np.load(value, mmap_mode="r", allow_pickle=False)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def score_pair(z0, zi, zj, targets, chunk_size=128):
    """Full-vocabulary exact identity; log-space avoids division by tiny p0.

    C=sum_v p_i(v)*p_j(v)/p_0(v)>0. It equals
    1+sum_v (p_i-p0)*(p_j-p0)/p0, without cancellation.
    direct_vector is mean squared L2 logit perturbation per token (not NLL).
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    arrays = [_array(x) for x in (z0, zi, zj)]
    targets = torch.as_tensor(targets).flatten().cpu()
    if targets.is_floating_point() or targets.is_complex() or targets.dtype == torch.bool:
        raise ValueError("Targets must contain integer token IDs")
    targets = targets.long()
    if any(a.shape != arrays[0].shape for a in arrays) or arrays[0].ndim != 2:
        raise ValueError("All logits must have the same [tokens,vocabulary] shape")
    n = len(targets)
    if n == 0 or arrays[0].shape[0] != n:
        raise ValueError("Logits and targets must contain the same nonzero token count")
    if arrays[0].shape[1] < 1 or (targets < 0).any() or (targets >= arrays[0].shape[1]).any():
        raise ValueError("Target IDs must lie within the logit vocabulary")
    total = np.zeros(5, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        base, left, right = [
            torch.as_tensor(np.array(a[start:end], copy=True), dtype=torch.float64) for a in arrays
        ]
        if any(not torch.isfinite(logits).all() for logits in (base, left, right)):
            raise ValueError("Logits must contain finite values")
        y = targets[start:end]
        l0, li, lj = [F.log_softmax(z, dim=-1) for z in (base, left, right)]
        log_c = torch.logsumexp(li + lj - l0, dim=-1)
        row = torch.arange(end - start)
        additive = -li[row, y] - lj[row, y] + l0[row, y]
        predicted = left + right - base
        direct_nll = F.cross_entropy(predicted, y, reduction="sum")
        mse = ((left - base) + (right - base)).square().sum(dim=-1).sum()
        total += [
            float((additive + log_c).sum()),
            float(additive.sum()),
            float(mse),
            float(direct_nll),
            float(log_c.sum()),
        ]
    return PairScore(*(total / n).tolist())


def prediction_metrics(rows, method="proposed", top_k=5):
    if method not in ("proposed", "additive", "direct_vector"):
        raise ValueError(f"Unknown ranking method {method}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not rows:
        return {"pairs": 0, "spearman": None, "mae": None, "top5_hit": None}
    actual = np.array([r["actual_loss"] for r in rows])
    predicted = np.array([r[method] for r in rows])
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted scores must be finite")
    if len(rows) < 2 or np.ptp(actual) == 0 or np.ptp(predicted) == 0:
        rho = None
    else:
        rho = float(spearmanr(actual, predicted).statistic)
        if not math.isfinite(rho):
            rho = None
    order = np.argsort(predicted, kind="stable")[:top_k]
    # Tied optima count as hits; one value is a trial outcome, not a series rate.
    winners = np.flatnonzero(np.isclose(actual, actual.min(), rtol=0, atol=1e-10))
    hit = bool(set(winners.tolist()).intersection(order.tolist()))
    return {
        "pairs": len(rows),
        "spearman": rho,
        "mae": None if method == "direct_vector" else float(np.mean(abs(actual - predicted))),
        "top5_hit": hit,
        "top_k": min(top_k, len(rows)),
        "max_identity_error": float(max(abs(r["proposed"] - r["predicted_nll"]) for r in rows)),
    }


@torch.inference_mode()
def score_pair_grid(
    base_path, down_paths, up_paths, targets, device="cpu", token_chunk=8, include_direct=True
):
    """All pair scores using exact full-vocabulary batched matrix products.

    C_ij = <p_i/sqrt(p0),p_j/sqrt(p0)>. Per-vector max shifts prevent
    overflow; zero or subnormal inner products use the original logsumexp.
    This changes execution, not the mathematical criterion or vocabulary.
    """
    if isinstance(token_chunk, bool) or not isinstance(token_chunk, int) or token_chunk < 1:
        raise ValueError("token_chunk must be a positive integer")
    base = _array(base_path)
    downs, ups = [_array(p) for p in down_paths], [_array(p) for p in up_paths]
    targets = torch.as_tensor(targets).flatten()
    if targets.is_floating_point() or targets.is_complex() or targets.dtype == torch.bool:
        raise ValueError("Targets must contain integer token IDs")
    targets = targets.long()
    n = len(targets)
    if not downs or not ups or not n or base.ndim != 2 or base.shape[0] != n:
        raise ValueError("Nonempty paired logit lists and aligned targets required")
    if any(x.shape != base.shape for x in downs + ups):
        raise ValueError("All logits must have matching shapes")
    if base.shape[1] < 1 or (targets < 0).any() or (targets >= base.shape[1]).any():
        raise ValueError("Target IDs must lie within the logit vocabulary")
    shape = (len(downs), len(ups))
    log_c_sum = torch.zeros(shape, dtype=torch.float64, device=device)
    mse_sum = torch.zeros_like(log_c_sum)
    left_loss = torch.zeros(len(downs), dtype=torch.float64, device=device)
    right_loss = torch.zeros(len(ups), dtype=torch.float64, device=device)
    base_loss = torch.zeros((), dtype=torch.float64, device=device)
    for start in range(0, n, token_chunk):
        end = min(n, start + token_chunk)
        z0 = torch.tensor(np.array(base[start:end]), dtype=torch.float64, device=device)
        zi = torch.tensor(np.stack([x[start:end] for x in downs], axis=1), dtype=torch.float64, device=device)
        zj = torch.tensor(np.stack([x[start:end] for x in ups], axis=1), dtype=torch.float64, device=device)
        if not all(bool(torch.isfinite(z).all()) for z in (z0, zi, zj)):
            raise ValueError("Logits must be finite")
        y = targets[start:end].to(device)
        lp0 = F.log_softmax(z0, dim=-1)
        lpi, lpj = F.log_softmax(zi, dim=-1), F.log_softmax(zj, dim=-1)
        base_loss -= lp0.gather(-1, y[:, None]).sum()
        left_loss -= lpi.gather(-1, y[:, None, None].expand(-1, len(downs), 1)).sum(dim=(0, 2))
        right_loss -= lpj.gather(-1, y[:, None, None].expand(-1, len(ups), 1)).sum(dim=(0, 2))
        ai, aj = lpi - 0.5 * lp0[:, None, :], lpj - 0.5 * lp0[:, None, :]
        shift_i, shift_j = ai.amax(dim=-1), aj.amax(dim=-1)
        products = torch.bmm((ai - shift_i[..., None]).exp(), (aj - shift_j[..., None]).exp().transpose(1, 2))
        log_c = products.log() + shift_i[:, :, None] + shift_j[:, None, :]
        # A nonzero subnormal sum can have large relative error too, so checking
        # only log(0) would silently corrupt scores near the underflow boundary.
        bad = ((~torch.isfinite(log_c)) | (products < torch.finfo(products.dtype).tiny)).nonzero().tolist()
        for token, i, j in bad:
            log_c[token, i, j] = torch.logsumexp(lpi[token, i] + lpj[token, j] - lp0[token], dim=-1)
        log_c_sum += log_c.sum(dim=0)
        if include_direct:
            di, dj = zi - z0[:, None, :], zj - z0[:, None, :]
            cross = torch.bmm(di, dj.transpose(1, 2))
            mse_sum += (di.square().sum(-1)[:, :, None] + dj.square().sum(-1)[:, None, :] + 2 * cross).sum(0)
    additive = (left_loss[:, None] + right_loss[None, :] - base_loss) / n
    compensation = log_c_sum / n
    result = {
        "additive": additive.cpu().numpy(),
        "proposed": (additive + compensation).cpu().numpy(),
        "mean_log_compensation": compensation.cpu().numpy(),
    }
    if include_direct:
        result["direct_vector"] = (mse_sum / n).clamp(min=0).cpu().numpy()
    return result


@torch.inference_mode()
def score_direct_grid(base_path, down_paths, up_paths, device="cpu", token_chunk=8):
    """Direct-vector MSE baseline without computing probability-based scores."""
    if isinstance(token_chunk, bool) or not isinstance(token_chunk, int) or token_chunk < 1:
        raise ValueError("token_chunk must be a positive integer")
    base = _array(base_path)
    downs, ups = [_array(p) for p in down_paths], [_array(p) for p in up_paths]
    if not downs or not ups or base.ndim != 2 or not all(base.shape):
        raise ValueError("Nonempty [tokens,vocabulary] arrays required")
    if any(x.shape != base.shape for x in downs + ups):
        raise ValueError("All logits must have matching shapes")
    total = torch.zeros((len(downs), len(ups)), dtype=torch.float64, device=device)
    for start in range(0, len(base), token_chunk):
        end = start + token_chunk
        z0 = torch.tensor(np.array(base[start:end]), dtype=torch.float64, device=device)
        di = (
            torch.tensor(np.stack([x[start:end] for x in downs], axis=1), dtype=torch.float64, device=device)
            - z0[:, None, :]
        )
        dj = (
            torch.tensor(np.stack([x[start:end] for x in ups], axis=1), dtype=torch.float64, device=device)
            - z0[:, None, :]
        )
        if not all(bool(torch.isfinite(z).all()) for z in (z0, di, dj)):
            raise ValueError("Logits and perturbations must be finite")
        total += (
            di.square().sum(-1)[:, :, None]
            + dj.square().sum(-1)[:, None, :]
            + 2 * torch.bmm(di, dj.transpose(1, 2))
        ).sum(0)
    return {"direct_vector": (total / len(base)).clamp(min=0).cpu().numpy()}
