"""Budgeted mixed precision search with measured interaction residuals.

All methods use the same frozen GPTQ candidates, scalar preselection, pair
budget, validation gate and stopping rule. ``adaptive_ca`` fits a small ridge
model to already observed joint-loss residuals, selecting the next pair by an
optimistic score. Its uncertainty is a heuristic, not a confidence interval.
No test data are accepted by the search API.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


from .artifacts import write_json


def assignment_id(names, config):
    return "".join(str(config[name]) for name in names)


def updated(config, changes):
    return {**config, **changes}


def adjacent(bits):
    if bits not in (3, 4, 5):
        raise ValueError("Only 3/4/5-bit bank candidates are allowed")
    return [value for value in (bits - 1, bits + 1) if 3 <= value <= 5]


class SearchEvaluator:
    """Memoized scalar losses; temporary full-vocabulary GPU logit capture.

    The cache is keyed by the COMPLETE assignment and split. Each method accounts
    for all required shared evaluations once, plus its actual extra logit passes.
    Scalar cache hits across methods cannot silently make later methods cheaper.
    """

    def __init__(self, bank, search, validation, output_dir):
        self.bank = bank
        self.blocks = {"search": search, "validation": validation}
        self.output_dir = Path(output_dir)
        self.cache_path = self.output_dir / "evaluation_cache.json"
        self.bank_identity = hashlib.sha256(
            json.dumps(
                {"metadata": bank.metadata, "names": list(bank.names)}, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        self.cache = {}
        if self.cache_path.exists():
            previous = json.loads(self.cache_path.read_text())
            if previous.get("data_hashes") != self.data_hashes():
                raise ValueError("Search cache belongs to different input tensors")
            if previous.get("bank_identity") != self.bank_identity:
                raise ValueError("Search cache belongs to a different candidate bank")
            self.cache = previous["records"]
        self.actual_calls = 0
        self.actual_tokens = 0
        self.accounted = set()
        self.equivalent_tokens = 0
        self.equivalent_calls = 0
        self.reused_seconds = 0.0
        self.model = bank.model.eval()
        self.device = next(self.model.parameters()).device

    def data_hashes(self):
        return {
            key: hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
            for key, value in self.blocks.items()
        }

    def key(self, config, split):
        return split + ":" + assignment_id(self.bank.names, config)

    def flush(self):
        write_json(
            self.cache_path,
            {"data_hashes": self.data_hashes(), "bank_identity": self.bank_identity, "records": self.cache},
        )

    def begin_accounting(self, shared_keys=()):
        self.accounted = set()
        self.equivalent_tokens = self.equivalent_calls = 0
        self.reused_seconds = 0.0
        for key in shared_keys:
            self._charge(key, self.cache[key], reused=True)
        return {"calls": self.actual_calls, "tokens": self.actual_tokens, "time": time.perf_counter()}

    def _charge(self, key, record, *, reused, extra=False):
        if key not in self.accounted or extra:
            self.accounted.add(key)
            self.equivalent_calls += 1
            self.equivalent_tokens += record["tokens"]
            if reused:
                self.reused_seconds += record["measurement_seconds"]

    def finish_accounting(self, before):
        elapsed = time.perf_counter() - before["time"]
        return {
            "actual_forward_sweeps": self.actual_calls - before["calls"],
            "actual_forward_tokens": self.actual_tokens - before["tokens"],
            "standalone_equivalent_forward_sweeps": self.equivalent_calls,
            "standalone_equivalent_forward_tokens": self.equivalent_tokens,
            "actual_selection_seconds": elapsed,
            "reused_measurement_seconds": self.reused_seconds,
            "standalone_equivalent_seconds": elapsed + self.reused_seconds,
            "time_caveat": "Shared host; reused measurements attributed at their recorded duration. Not an isolated runtime benchmark.",
        }

    @torch.inference_mode()
    def measure(self, config, split="search", capture=False):
        if split not in self.blocks:
            raise ValueError("Search evaluator can access only search and validation splits")
        key = self.key(config, split)
        if key in self.cache and not capture:
            record = self.cache[key]
            self._charge(key, record, reused=True)
            return record, None
        already_charged = key in self.accounted
        blocks = self.blocks[split]
        losses, logits = [], []
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with self.bank.temporary_config(config):
            for row in blocks:
                inputs = row[None, :-1].to(self.device)
                out = self.model(input_ids=inputs, use_cache=False).logits[0]
                targets = row[1:].to(self.device)
                losses.append(float(F.cross_entropy(out.float(), targets, reduction="mean")))
                if capture:
                    # Preserve the model's actual output dtype, with no lossy conversion.
                    logits.append(out.detach().clone())
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        loss = float(np.mean(losses))
        if not math.isfinite(loss):
            raise ValueError("Non-finite model loss")
        record = {
            "loss": loss,
            "perplexity": math.exp(loss),
            "block_losses": losses,
            "tokens": int(blocks.numel() - len(blocks)),
            "measurement_seconds": time.perf_counter() - started,
            "logit_dtype": str(out.dtype),
        }
        if key in self.cache and abs(self.cache[key]["loss"] - loss) > 2e-6:
            raise ValueError("Identical assignment produced inconsistent cached loss")
        # A capture includes clone/cat work and must not overwrite the original
        # scalar timing, otherwise subsequent methods receive inflated costs.
        if key not in self.cache:
            self.cache[key] = record
        self.actual_calls += 1
        self.actual_tokens += record["tokens"]
        self._charge(key, record, reused=False, extra=already_charged)
        return record, torch.cat(logits, dim=0) if capture else None


def scalar_sensitivity(bank, evaluator, config, names, progress=None):
    baseline, _ = evaluator.measure(config)
    base_bytes = bank.model_bytes(config)
    actions = []
    for index, name in enumerate(names):
        for bits in adjacent(config[name]):
            candidate = updated(config, {name: bits})
            record, _ = evaluator.measure(candidate)
            byte_delta = bank.model_bytes(candidate) - base_bytes
            actions.append(
                {
                    "name": name,
                    "from_bits": config[name],
                    "bits": bits,
                    "loss": record["loss"],
                    "delta_loss": record["loss"] - baseline["loss"],
                    "delta_bytes": byte_delta,
                    "key": evaluator.key(candidate, "search"),
                }
            )
        if (index + 1) % 16 == 0 or index + 1 == len(names):
            evaluator.flush()
            if progress:
                progress({"phase": "sensitivity", "completed": index + 1, "total": len(names)})
    return {
        "baseline": baseline,
        "actions": actions,
        "config": dict(config),
        "baseline_key": evaluator.key(config, "search"),
    }


def select_scope(actions, count=32):
    """Union of strongest down/up candidates, then alternating ranked fill."""
    down = sorted(
        (a for a in actions if a["bits"] < a["from_bits"]),
        key=lambda a: (a["delta_loss"] / abs(a["delta_bytes"]), a["name"]),
    )
    up = sorted(
        (a for a in actions if a["bits"] > a["from_bits"]),
        key=lambda a: (a["delta_loss"] / abs(a["delta_bytes"]), a["name"]),
    )
    names = []
    for left, right in zip(down, up):
        for action in (left, right):
            if action["name"] not in names:
                names.append(action["name"])
                if len(names) == count:
                    return names
    return names


def budget_seed(bank, initial, budget):
    """Shared scalar initialization: fit the cap, then spend free bytes on W5.

    The upward fill matters when 8-bit endpoints free storage. Only measured
    negative-loss W4->W5 actions are used, and a downgraded matrix is not silently
    treated as if it were still W4. This seed is reported as its own control.
    """
    config = dict(initial["config"])
    downs = sorted(
        (a for a in initial["actions"] if a["bits"] < a["from_bits"]),
        key=lambda a: (a["delta_loss"] / abs(a["delta_bytes"]), a["name"]),
    )
    used = []
    for action in downs:
        if bank.model_bytes(config) <= budget:
            break
        config[action["name"]] = action["bits"]
        used.append(action["name"])
    if bank.model_bytes(config) > budget:
        raise ValueError("Budget cannot be reached using the available downward actions")
    ups = sorted(
        (a for a in initial["actions"] if a["bits"] > a["from_bits"] and a["delta_loss"] < 0),
        key=lambda a: (a["delta_loss"] / abs(a["delta_bytes"]), a["name"]),
    )
    for action in ups:
        if config[action["name"]] != action["from_bits"]:
            continue
        candidate = updated(config, {action["name"]: action["bits"]})
        if bank.model_bytes(candidate) <= budget:
            config = candidate
    return config, used


def seed_scope(initial, seed, count=32):
    """Preselect only adjacent actions reachable from the shared budget seed.

    Initial measurements are around W4. At a W3/W5 seed coordinate the only
    available neighbour is its return to W4; negate that measured delta and byte
    change. These are selection proxies, not new measured seed losses. All chosen
    coordinates are remeasured on the actual seed before any pair ranking.
    """
    proxies = []
    for action in initial["actions"]:
        current = seed[action["name"]]
        if current == action["from_bits"]:
            target, sign = action["bits"], 1
        elif current == action["bits"]:
            target, sign = action["from_bits"], -1
        else:
            continue
        proxies.append(
            {
                "name": action["name"],
                "from_bits": current,
                "bits": target,
                "delta_loss": sign * action["delta_loss"],
                "delta_bytes": sign * action["delta_bytes"],
                "source_action_key": action["key"],
                "source_sign": sign,
                "loss_semantics": "W4-anchor screening proxy, not a measured loss change on the mixed seed",
            }
        )
    names = select_scope(proxies, count)
    for proxy in proxies:
        proxy["proxy_delta_loss"] = proxy.pop("delta_loss")
    return {"names": names, "screening_actions": proxies}


@torch.inference_mode()
def ca_pair_scores(base, downs, ups, targets, token_chunk=32):
    """Exact full-vocabulary composed-logit NLL via stable FP64 products.

    Inputs keep their native output precision. Internal arithmetic is FP64; no
    vocabulary truncation, logit sketch, label subsampling or top-k approximation.
    """
    if not downs or not ups or any(x.shape != base.shape for x in downs + ups):
        raise ValueError("Nonempty, aligned logit matrices required")
    if base.ndim != 2 or base.shape[0] != targets.numel():
        raise ValueError("Target/logit mismatch")
    device = base.device
    y = targets.reshape(-1).to(device)
    total = torch.zeros((len(downs), len(ups)), dtype=torch.float64, device=device)
    for start in range(0, len(y), token_chunk):
        stop = min(start + token_chunk, len(y))
        z0 = base[start:stop].double()
        zi = torch.stack([x[start:stop] for x in downs], dim=1).double()
        zj = torch.stack([x[start:stop] for x in ups], dim=1).double()
        lp0 = F.log_softmax(z0, dim=-1)
        lpi, lpj = F.log_softmax(zi, dim=-1), F.log_softmax(zj, dim=-1)
        ai, aj = lpi - 0.5 * lp0[:, None, :], lpj - 0.5 * lp0[:, None, :]
        si, sj = ai.amax(dim=-1), aj.amax(dim=-1)
        products = torch.bmm((ai - si[..., None]).exp(), (aj - sj[..., None]).exp().transpose(1, 2))
        log_c = products.log() + si[:, :, None] + sj[:, None, :]
        bad = (~torch.isfinite(log_c)) | (products < torch.finfo(torch.float64).tiny * 16)
        for t, i, j in bad.nonzero().tolist():
            log_c[t, i, j] = torch.logsumexp(lpi[t, i] + lpj[t, j] - lp0[t], dim=0)
        labels = y[start:stop]
        li = -lpi.gather(-1, labels[:, None, None].expand(-1, len(downs), 1)).squeeze(-1)
        lj = -lpj.gather(-1, labels[:, None, None].expand(-1, len(ups), 1)).squeeze(-1)
        l0 = -lp0.gather(-1, labels[:, None]).squeeze(-1)
        total += (li[:, :, None] + lj[:, None, :] - l0[:, None, None] + log_c).sum(dim=0)
    values = (total / len(y)).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite CA predictions")
    return values


def shortlist_pairs(bank, evaluator, sensitivity, budget, top_actions=12, compute_ca=True):
    config = sensitivity["config"]
    actions = sensitivity["actions"]
    downs = sorted(
        (a for a in actions if a["bits"] < a["from_bits"]),
        key=lambda a: (a["delta_loss"] / abs(a["delta_bytes"]), a["name"]),
    )[:top_actions]
    ups = sorted(
        (a for a in actions if a["bits"] > a["from_bits"]),
        key=lambda a: (a["delta_loss"] / abs(a["delta_bytes"]), a["name"]),
    )[:top_actions]
    pairs = []
    for i, down in enumerate(downs):
        for j, up in enumerate(ups):
            if down["name"] == up["name"]:
                continue
            changes = {down["name"]: down["bits"], up["name"]: up["bits"]}
            payload = bank.model_bytes(updated(config, changes))
            if payload <= budget:
                pairs.append(
                    {
                        "down": down,
                        "up": up,
                        "i": i,
                        "j": j,
                        "changes": changes,
                        "payload_bytes": payload,
                        "additive": down["loss"] + up["loss"] - sensitivity["baseline"]["loss"],
                    }
                )
    if not pairs or not compute_ca:
        return pairs
    _, base = evaluator.measure(config, capture=True)
    down_logits, up_logits = [], []
    for group, destination in ((downs, down_logits), (ups, up_logits)):
        for action in group:
            _, logits = evaluator.measure(updated(config, {action["name"]: action["bits"]}), capture=True)
            destination.append(logits)
    values = ca_pair_scores(base, down_logits, up_logits, evaluator.blocks["search"][:, 1:])
    for pair in pairs:
        pair["ca"] = float(values[pair["i"], pair["j"]])
        pair["compensation"] = pair["ca"] - pair["additive"]
    del base, down_logits, up_logits
    return pairs


def pair_features(pairs):
    features = []
    for pair in pairs:
        left, right = pair["down"], pair["up"]
        lparts, rparts = left["name"].split("."), right["name"].split(".")
        li, ri = int(lparts[2]), int(rparts[2])
        features.append(
            [
                left["delta_loss"],
                right["delta_loss"],
                pair["compensation"],
                abs(li - ri),
                float(li == ri),
                float(lparts[3] == rparts[3]),
                (left["delta_bytes"] + right["delta_bytes"]) / 1e6,
            ]
        )
    x = np.asarray(features, dtype=np.float64)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    x = (x - x.mean(axis=0)) / scale
    return np.column_stack((np.ones(len(x)), x))


class ResidualSelector:
    """Sequential ridge residual correction, with a transparent acquisition."""

    def __init__(self, pairs, ridge=1.0, optimism=1.0, warmup=4):
        if ridge <= 0 or optimism < 0 or warmup < 1:
            raise ValueError("Invalid residual selector parameters")
        self.prior = np.array([p["ca"] for p in pairs], dtype=np.float64)
        self.x = pair_features(pairs)
        self.ridge, self.optimism, self.warmup = ridge, optimism, warmup
        self.observed = {}

    def observe(self, index, actual):
        if index in self.observed or not math.isfinite(actual):
            raise ValueError("Observation must be new and finite")
        self.observed[int(index)] = float(actual)

    def next(self):
        available = np.array([i for i in range(len(self.prior)) if i not in self.observed], dtype=int)
        if not len(available):
            raise StopIteration
        if len(self.observed) < self.warmup:
            index = int(available[np.argmin(self.prior[available])])
            return index, {
                "phase": "warmup",
                "predicted": float(self.prior[index]),
                "residual_mean": 0.0,
                "uncertainty": None,
                "acquisition": float(self.prior[index]),
            }
        seen = np.array(list(self.observed), dtype=int)
        y = np.array(list(self.observed.values())) - self.prior[seen]
        train = self.x[seen]
        a = train.T @ train + self.ridge * np.eye(train.shape[1])
        coefficients = np.linalg.solve(a, train.T @ y)
        mean = self.x @ coefficients
        residual_scale = max(1e-5, float(np.sqrt(np.mean((y - train @ coefficients) ** 2))))
        variance = np.einsum("ij,ji->i", self.x, np.linalg.solve(a, self.x.T))
        uncertainty = residual_scale * np.sqrt(np.maximum(variance, 0.0))
        prediction = self.prior + mean
        acquisition = prediction - self.optimism * uncertainty
        index = int(available[np.argmin(acquisition[available])])
        return index, {
            "phase": "adaptive",
            "predicted": float(prediction[index]),
            "residual_mean": float(mean[index]),
            "uncertainty": float(uncertainty[index]),
            "acquisition": float(acquisition[index]),
            "observations_used": len(seen),
        }


def optimize_bank(
    bank,
    evaluator,
    initial,
    scope,
    output_dir,
    *,
    budget,
    method,
    max_iterations=6,
    pair_budget=12,
    top_actions=12,
    min_improvement=1e-5,
    progress=None,
):
    if method not in ("additive", "ca", "adaptive_ca"):
        raise ValueError("Unknown method")
    if min(max_iterations, pair_budget, top_actions) < 1:
        raise ValueError("Search limits must be positive")
    output_dir = Path(output_dir)
    result_path = output_dir / "selection.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    shared_keys = [initial["baseline_key"]] + [a["key"] for a in initial["actions"]]
    before = evaluator.begin_accounting(shared_keys)
    config, downgraded = budget_seed(bank, initial, budget)
    start_config = dict(config)
    validation, _ = evaluator.measure(config, "validation")
    start_validation = validation
    history = []
    stopped = "iteration_limit"
    for iteration in range(max_iterations):
        if progress:
            progress(
                {
                    "method": method,
                    "budget_bytes": budget,
                    "iteration": iteration,
                    "phase": "refresh",
                    "validation_nll": validation["loss"],
                }
            )
        sensitivity = scalar_sensitivity(bank, evaluator, config, scope, progress)
        pairs = shortlist_pairs(
            bank, evaluator, sensitivity, budget, top_actions, compute_ca=method != "additive"
        )
        if not pairs:
            stopped = "no_feasible_pairs"
            break
        selector = ResidualSelector(pairs) if method == "adaptive_ca" else None
        order = sorted(
            range(len(pairs)),
            key=lambda index: (pairs[index]["additive" if method == "additive" else "ca"], index),
        )
        probes = []
        for step in range(min(pair_budget, len(pairs))):
            if selector:
                index, acquisition = selector.next()
            else:
                index = order[step]
                score = pairs[index]["additive" if method == "additive" else "ca"]
                acquisition = {"phase": "static", "predicted": score, "acquisition": score}
            pair = pairs[index]
            record, _ = evaluator.measure(updated(config, pair["changes"]))
            if selector:
                selector.observe(index, record["loss"])
            probes.append({"index": index, "pair": pair, "actual_search": record, **acquisition})
        best = min(probes, key=lambda row: (row["actual_search"]["loss"], row["index"]))
        candidate = updated(config, best["pair"]["changes"])
        candidate_validation, _ = evaluator.measure(candidate, "validation")
        accepted = candidate_validation["loss"] < validation["loss"] - min_improvement
        item = {
            "iteration": iteration,
            "base_config": config,
            "base_validation": validation,
            "base_search": sensitivity["baseline"],
            "candidate_count": len(pairs),
            "probes": probes,
            "selected_index": best["index"],
            "candidate_config": candidate,
            "candidate_validation": candidate_validation,
            "accepted": accepted,
        }
        history.append(item)
        write_json(output_dir / f"iteration_{iteration:02d}.json", item)
        evaluator.flush()
        if accepted:
            config, validation = candidate, candidate_validation
        if progress:
            progress(
                {
                    "method": method,
                    "budget_bytes": budget,
                    "iteration": iteration,
                    "phase": "decision",
                    "accepted": accepted,
                    "validation_nll": validation["loss"],
                }
            )
        if not accepted:
            stopped = "no_validation_improvement"
            break
    costs = evaluator.finish_accounting(before)
    result = {
        "method": method,
        "budget_bytes": budget,
        "payload_bytes": bank.model_bytes(config),
        "config": config,
        "initial_config": start_config,
        "initial_downgrades": downgraded,
        "initial_upgrades": [name for name in bank.names if start_config[name] > initial["config"][name]],
        "initial_validation": start_validation,
        "validation": validation,
        "iterations": len(history),
        "accepted_steps": sum(h["accepted"] for h in history),
        "pair_probes": sum(len(h["probes"]) for h in history),
        "stop_reason": stopped,
        "search_scope": scope,
        "selection_parameters": {
            "max_iterations": max_iterations,
            "pair_budget": pair_budget,
            "top_actions_each_direction": top_actions,
            "min_improvement": min_improvement,
            "ridge": 1.0,
            "optimism": 1.0,
            "warmup": 4,
        },
        **costs,
    }
    if result["payload_bytes"] > budget:
        raise AssertionError("Search violated payload budget")
    write_json(result_path, result)
    evaluator.flush()
    return result
