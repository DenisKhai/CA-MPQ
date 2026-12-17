"""Algorithm invariants on analytic fixtures."""

import copy
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from adaptive_quant.enhanced_search import (
    SearchEvaluator,
    ResidualSelector,
    ca_pair_scores,
    budget_seed,
    scalar_sensitivity,
    select_scope,
    optimize_bank,
    seed_scope,
)


class FormulaLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.tensor([[0.0, 1.0, -0.5], [0.0, 1.0, -0.5], [0.0, 1.0, -0.5]]))

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.table[input_ids])


class FormulaBank:
    def __init__(self):
        self.names = tuple(f"model.layers.{i}.self_attn.q_proj" for i in range(4))
        self.model = FormulaLM()
        self.metadata = {"fixture": "analytic", "version": 1}
        self.config = dict.fromkeys(self.names, 4)
        self.set_config(self.config)

    def set_config(self, updates):
        self.config.update(updates)
        delta = np.array([self.config[name] - 4 for name in self.names])
        error = float(delta @ np.array([0.03, 0.04, 0.08, 0.12]) + 0.06 * delta[0] * delta[3])
        with torch.no_grad():
            self.model.table[:, 1] = 1.0 + error

    def model_bytes(self, updates=None):
        config = {**self.config, **(updates or {})}
        return 20 + sum(10 * config[name] for name in self.names)

    @contextmanager
    def temporary_config(self, updates):
        old = self.config.copy()
        try:
            self.set_config(updates)
            yield self
        finally:
            self.set_config(old)


def pair(i):
    return {
        "ca": 0.5 + i * 0.0001,
        "compensation": i * 0.00001,
        "down": {
            "name": f"model.layers.{i % 3}.self_attn.q_proj",
            "delta_loss": i * 0.01,
            "delta_bytes": -10,
        },
        "up": {"name": f"model.layers.{i % 4 + 3}.mlp.down_proj", "delta_loss": -0.02 * i, "delta_bytes": 10},
    }


class EnhancedSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_seed_scope_excludes_exhausted_upgrades_and_records_reversed_proxies(self):
        initial = {
            "actions": [
                {
                    "name": name,
                    "from_bits": 4,
                    "bits": bits,
                    "delta_loss": loss,
                    "delta_bytes": 100 * (bits - 4),
                    "key": name + str(bits),
                }
                for name, down, up in (("a", 0.3, -0.2), ("b", 0.1, -0.1), ("c", 0.2, -0.05))
                for bits, loss in ((3, down), (5, up))
            ]
        }
        result = seed_scope(initial, {"a": 5, "b": 3, "c": 4}, 3)
        records = result["screening_actions"]
        self.assertEqual(len(records), 4)
        self.assertEqual(
            {(r["name"], r["from_bits"], r["bits"]) for r in records},
            {("a", 5, 4), ("b", 3, 4), ("c", 4, 3), ("c", 4, 5)},
        )
        self.assertEqual(next(r for r in records if r["name"] == "a")["proxy_delta_loss"], 0.2)
        self.assertEqual(next(r for r in records if r["name"] == "b")["proxy_delta_loss"], -0.1)
        self.assertEqual(set(result["names"]), {"a", "b", "c"})
        self.assertTrue(all("not a measured" in r["loss_semantics"] for r in records))

    def test_exact_ca_matches_direct_composed_nll_and_shift_invariance(self):
        generator = torch.Generator().manual_seed(7)
        base = torch.randn(9, 13, generator=generator, dtype=torch.float64)
        downs = [base + 0.3 * torch.randn(9, 13, generator=generator, dtype=torch.float64) for _ in range(2)]
        ups = [base + 0.3 * torch.randn(9, 13, generator=generator, dtype=torch.float64) for _ in range(3)]
        targets = torch.randint(0, 13, (9,), generator=generator)
        measured = ca_pair_scores(base, downs, ups, targets, token_chunk=4)
        expected = np.array(
            [[float(F.cross_entropy(left + right - base, targets)) for right in ups] for left in downs]
        )
        np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-12)
        shifted = ca_pair_scores(base + 1000, [x + 1010 for x in downs], [x - 700 for x in ups], targets)
        np.testing.assert_allclose(shifted, expected, rtol=0, atol=1e-12)

    def test_selector_uses_only_seen_observations_and_never_repeats(self):
        pairs = [pair(i) for i in range(12)]
        selector = ResidualSelector(pairs)
        seen = []
        for step in range(12):
            index, info = selector.next()
            self.assertNotIn(index, seen)
            if step < 4:
                self.assertEqual(index, step)
                self.assertEqual(info["phase"], "warmup")
            else:
                self.assertEqual(info["observations_used"], step)
                self.assertTrue(np.isfinite(info["acquisition"]))
            selector.observe(index, pairs[index]["ca"] + index * 0.0002)
            seen.append(index)
        with self.assertRaises(StopIteration):
            selector.next()
        with self.assertRaises(ValueError):
            selector.observe(0, 0.1)

    def test_cache_identity_capture_timing_and_test_access(self):
        bank = FormulaBank()
        blocks = torch.ones(2, 5, dtype=torch.long)
        with tempfile.TemporaryDirectory() as temporary:
            evaluator = SearchEvaluator(bank, blocks, blocks, temporary)
            record, _ = evaluator.measure(bank.config)
            key = evaluator.key(bank.config, "search")
            saved = copy.deepcopy(evaluator.cache[key])
            _, logits = evaluator.measure(bank.config, capture=True)
            self.assertEqual(logits.shape, (8, 3))
            self.assertEqual(evaluator.cache[key], saved)
            evaluator.flush()
            with self.assertRaises(ValueError):
                evaluator.measure(bank.config, "test")
            before = evaluator.begin_accounting([key])
            evaluator.measure(bank.config)
            costs = evaluator.finish_accounting(before)
            self.assertEqual(costs["actual_forward_tokens"], 0)
            self.assertEqual(costs["standalone_equivalent_forward_tokens"], 8)
            bank.metadata["version"] = 2
            with self.assertRaises(ValueError):
                SearchEvaluator(bank, blocks, blocks, temporary)

    def test_budget_and_full_search_restore_model_for_all_methods(self):
        bank = FormulaBank()
        blocks = torch.ones(2, 5, dtype=torch.long)
        base = bank.config.copy()
        with tempfile.TemporaryDirectory() as temporary:
            evaluator = SearchEvaluator(bank, blocks, blocks, temporary)
            initial = scalar_sensitivity(bank, evaluator, base, bank.names)
            scope = select_scope(initial["actions"], 4)
            self.assertEqual(set(scope), set(bank.names))
            seed, downgrades = budget_seed(bank, initial, 160)
            self.assertLessEqual(bank.model_bytes(seed), 160)
            self.assertEqual(len(downgrades), 2)
            with self.assertRaises(ValueError):
                budget_seed(bank, initial, 10)
            for method in ("additive", "ca", "adaptive_ca"):
                with self.subTest(method=method):
                    result = optimize_bank(
                        bank,
                        evaluator,
                        initial,
                        scope,
                        Path(temporary) / method,
                        budget=bank.model_bytes(base),
                        method=method,
                        max_iterations=2,
                        pair_budget=6,
                        top_actions=4,
                    )
                    self.assertLessEqual(result["payload_bytes"], result["budget_bytes"])
                    self.assertLessEqual(result["validation"]["loss"], result["initial_validation"]["loss"])
                    self.assertEqual(bank.config, base)
                    self.assertLessEqual(result["pair_probes"], 12)
                    self.assertGreater(result["standalone_equivalent_forward_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
