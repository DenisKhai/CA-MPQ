"""Integration checks using actual model forwards, quantization and logit files."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from adaptive_quant.evaluation import Evaluator, tensor_hash
from adaptive_quant.quantization import QuantizedModel
from adaptive_quant.scoring import prediction_metrics, score_pair
from adaptive_quant.search import exhaustive_pairs, measure_sensitivity, optimize, rank_pairs


class TinyCausalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(13, 8)
        self.first = nn.Linear(8, 8, bias=False)
        self.second = nn.Linear(8, 8, bias=False)
        self.third = nn.Linear(8, 8, bias=False)
        self.lm_head = nn.Linear(8, 13, bias=False)

    def forward(self, input_ids, use_cache=False):
        hidden = self.embedding(input_ids)
        hidden = hidden + torch.tanh(self.first(hidden))
        hidden = hidden + torch.tanh(self.second(hidden))
        hidden = hidden + torch.tanh(self.third(hidden))
        return SimpleNamespace(logits=self.lm_head(hidden))


class TrackingEvaluator(Evaluator):
    def __init__(self, model, batch_size=2):
        super().__init__(model, batch_size=batch_size)
        self.inputs = []

    def evaluate(self, blocks, logits_path=None):
        self.inputs.append((tensor_hash(blocks), logits_path is not None))
        return super().evaluate(blocks, logits_path)


class SearchIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(43)
        self.model = TinyCausalModel()
        self.quantizer = QuantizedModel(self.model, group_size=4)
        self.quantizer.set_config(dict.fromkeys(self.quantizer.names, 4))
        self.evaluator = TrackingEvaluator(self.model)
        self.calibration = torch.randint(0, 6, (5, 7))
        self.validation = torch.randint(7, 13, (4, 7))
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def sensitivity(self):
        return measure_sensitivity(
            self.quantizer, self.evaluator, self.calibration, self.output / "sensitivity"
        )

    def assert_state_equal(self, previous):
        for name, value in previous.items():
            torch.testing.assert_close(self.model.state_dict()[name], value, atol=0, rtol=0)

    def test_evaluator_loss_target_alignment_and_batch_counts(self):
        path = self.output / "evaluated.npy"
        result = self.evaluator.evaluate(self.calibration, path)
        with torch.no_grad():
            logits = self.model(self.calibration[:, :-1]).logits.flatten(0, 1)
            targets = self.calibration[:, 1:].reshape(-1)
            expected = F.cross_entropy(logits, targets).item()
        self.assertAlmostEqual(result.loss, expected, places=6)
        self.assertEqual(result.tokens, 30)
        self.assertEqual(self.evaluator.sweeps, 1)
        self.assertEqual(self.evaluator.forward_batches, 3)
        np.testing.assert_allclose(np.load(path), logits.numpy(), rtol=1e-6, atol=1e-6)
        metadata = json.loads(Path(str(path) + ".json").read_text())
        self.assertEqual(metadata["input_sha256"], tensor_hash(self.calibration))
        self.assertIsNone(result.peak_vram_bytes)

    def test_sensitivity_restores_model_and_records_all_six_single_moves(self):
        previous = copy.deepcopy(self.model.state_dict())
        result = self.sensitivity()
        self.assertEqual(len(result["variants"]), 6)
        self.assertEqual(self.evaluator.sweeps, 7)
        self.assertEqual(self.evaluator.forward_batches, 21)
        self.assertEqual(self.quantizer.config, dict.fromkeys(self.quantizer.names, 4))
        self.assert_state_equal(previous)
        expected_cache = 7 * 30 * 13 * 4
        self.assertEqual(result["estimated_cache_bytes"], expected_cache)
        for variant in result["variants"]:
            self.assertTrue(Path(variant["logits_path"]).is_file())
            self.assertAlmostEqual(variant["delta_loss"], variant["loss"] - result["baseline"]["loss"])

    def test_exhaustive_pairs_obey_budget_restore_weights_and_count_sweeps(self):
        sensitivity = self.sensitivity()
        previous = copy.deepcopy(self.model.state_dict())
        baseline_bytes = self.quantizer.model_bytes()
        result = exhaustive_pairs(
            sensitivity, self.quantizer, self.evaluator, self.calibration, baseline_bytes
        )
        self.assertEqual(len(result["pairs"]), 6)
        self.assertEqual(result["actual_pair_sweeps"], 6)
        self.assertEqual(self.evaluator.sweeps, 13)
        for row in result["pairs"]:
            self.assertLessEqual(row["size_bytes"], baseline_bytes)
            self.assertNotEqual(row["down"], row["up"])
            self.assertAlmostEqual(row["proposed"], row["predicted_nll"], places=12)
            self.assertAlmostEqual(row["prediction_residual"], row["actual_loss"] - row["proposed"])
        self.assert_state_equal(previous)
        self.assertIsNone(result["metrics"]["direct_vector"]["mae"])
        infeasible = rank_pairs(
            sensitivity, self.quantizer, self.calibration[:, 1:].reshape(-1), baseline_bytes - 1
        )
        self.assertEqual(infeasible, [])

    def test_budget_initialization_reaches_all_w3_with_measured_counts(self):
        minimum = self.quantizer.model_bytes(dict.fromkeys(self.quantizer.names, 3))
        result = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "budget",
            budget_bytes=minimum,
            max_iterations=0,
        )
        self.assertEqual(result["size_bytes"], minimum)
        self.assertEqual(result["config"], dict.fromkeys(self.quantizer.names, 3))
        self.assertEqual(len(result["history"]), 3)
        self.assertEqual(result["sweeps"], 1 + 3 + 2 + 1)
        self.assertTrue(all(entry["stage"] == "budget_initialization" for entry in result["history"]))
        self.assertTrue(all(digest == tensor_hash(self.validation) for digest, _ in self.evaluator.inputs))

    def test_budget_initialization_cache_preserves_decisions_and_counts_shared_work(self):
        w4 = dict(self.quantizer.config)
        minimum = self.quantizer.model_bytes(dict.fromkeys(self.quantizer.names, 3))
        cache = {}
        first = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "first_init",
            budget_bytes=minimum,
            method="additive",
            max_iterations=0,
            budget_initialization_cache=cache,
        )
        self.quantizer.set_config(w4)
        second = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "cached_init",
            budget_bytes=minimum,
            method="proposed",
            max_iterations=0,
            budget_initialization_cache=cache,
        )
        self.assertEqual(second["config"], first["config"])
        self.assertEqual(second["history"], first["history"])
        self.assertEqual(second["validation_loss"], first["validation_loss"])
        self.assertEqual(first["sweeps"], 7)
        self.assertEqual(second["sweeps"], 1)
        self.assertEqual(first["budget_initialization_sweeps"], 6)
        self.assertEqual(second["budget_initialization_sweeps"], 0)
        self.assertFalse(first["reused_budget_initialization"])
        self.assertTrue(second["reused_budget_initialization"])
        self.assertEqual(first["shared_initialization_sweeps"], 0)
        self.assertEqual(first["shared_initialization_seconds"], 0)
        self.assertEqual(second["shared_initialization_sweeps"], 6)
        self.assertGreater(second["shared_initialization_seconds"], 0)
        self.assertEqual(second["shared_initialization_seconds"], first["budget_initialization_seconds"])
        self.assertEqual(second["sweeps"] + second["shared_initialization_sweeps"], first["sweeps"])
        # Returned history can be edited without corrupting the reusable entry.
        second["history"][0]["update"].clear()
        self.assertTrue(next(iter(cache.values()))["history"][0]["update"])

    def test_budget_initialization_cache_rejects_different_validation(self):
        w4 = dict(self.quantizer.config)
        minimum = self.quantizer.model_bytes(dict.fromkeys(self.quantizer.names, 3))
        cache = {}
        optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "original_validation",
            budget_bytes=minimum,
            max_iterations=0,
            budget_initialization_cache=cache,
        )
        self.quantizer.set_config(w4)
        changed = self.validation.roll(1, dims=1)
        result = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            changed,
            self.output / "changed_validation",
            budget_bytes=minimum,
            max_iterations=0,
            budget_initialization_cache=cache,
        )
        self.assertFalse(result["reused_budget_initialization"])
        self.assertEqual(result["shared_initialization_sweeps"], 0)
        self.assertEqual(result["sweeps"], 7)
        self.assertEqual(len(cache), 2)

    def test_budget_cache_reuses_only_initialization_not_search_evaluations(self):
        w4 = dict(self.quantizer.config)
        budget = self.quantizer.model_bytes({"first": 3})
        cache = {}
        first = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "first_search",
            budget_bytes=budget,
            max_iterations=1,
            top_k=1,
            budget_initialization_cache=cache,
        )
        self.quantizer.set_config(w4)
        second = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "cached_search",
            budget_bytes=budget,
            max_iterations=1,
            top_k=1,
            budget_initialization_cache=cache,
        )
        self.assertTrue(second["reused_budget_initialization"])
        self.assertGreater(second["sweeps"], 1)
        self.assertEqual(first["sweeps"] - second["sweeps"], second["shared_initialization_sweeps"])
        self.assertEqual(second["config"], first["config"])
        self.assertEqual(second["validation_loss"], first["validation_loss"])
        for result in (first, second):
            for record in result["history"]:
                record.pop("ranking_seconds", None)
        self.assertEqual(second["history"], first["history"])

    def test_infeasible_budget_performs_no_forward_and_keeps_model(self):
        previous = copy.deepcopy(self.model.state_dict())
        minimum = self.quantizer.model_bytes(dict.fromkeys(self.quantizer.names, 3))
        result = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "impossible",
            budget_bytes=minimum - 1,
        )
        self.assertEqual(result["status"], "infeasible")
        self.assertEqual(result["sweeps"], 0)
        self.assertEqual(self.evaluator.sweeps, 0)
        self.assert_state_equal(previous)

    def test_search_uses_calibration_for_scores_validation_for_acceptance(self):
        budget = self.quantizer.model_bytes()
        result = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "search",
            budget_bytes=budget,
            max_iterations=2,
            top_k=2,
        )
        self.assertLessEqual(result["size_bytes"], budget)
        self.assertEqual(result["sweeps"], self.evaluator.sweeps)
        self.assertTrue((self.output / "search" / "search.json").is_file())
        calibration_hash, validation_hash = tensor_hash(self.calibration), tensor_hash(self.validation)
        for digest, saved_logits in self.evaluator.inputs:
            self.assertEqual(digest, calibration_hash if saved_logits else validation_hash)
        expected_sweeps = 1
        current_config = dict.fromkeys(self.quantizer.names, 4)
        for record in result["history"]:
            expected_sweeps += 1 + sum(2 if bits == 4 else 1 for bits in current_config.values())
            expected_sweeps += len(record["tested"])
            self.assertLessEqual(len(record["tested"]), 2)
            if record["accepted"]:
                chosen_loss = min(candidate["validation_loss"] for candidate in record["tested"])
                self.assertLess(chosen_loss, record["validation_before"] - 1e-6)
                current_config.update(record["update"])
        self.assertEqual(result["sweeps"], expected_sweeps)
        self.assertEqual(result["config"], current_config)

    def test_shared_sensitivity_respects_restricted_matrix_names(self):
        sensitivity = self.sensitivity()
        before = self.evaluator.sweeps
        selected = ["first", "second"]
        result = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "restricted",
            budget_bytes=self.quantizer.model_bytes(),
            initial_sensitivity=sensitivity,
            names=selected,
            top_k=6,
            max_iterations=1,
        )
        self.assertEqual(result["history"][0]["candidates"], 2)
        for row in result["history"][0]["tested"]:
            self.assertTrue(set(row["update"]).issubset(selected))
        self.assertEqual(result["sweeps"], self.evaluator.sweeps - before)
        self.assertEqual(result["shared_sensitivity_sweeps"], 7)

    def test_stale_sensitivity_is_rejected(self):
        sensitivity = self.sensitivity()
        self.quantizer.set_config({"first": 3})
        with self.assertRaises(ValueError):
            rank_pairs(sensitivity, self.quantizer, self.calibration[:, 1:].reshape(-1), 10**9)

    def test_sensitivity_restores_after_a_failed_real_evaluation(self):
        class FailAfterSecondSweep(Evaluator):
            def evaluate(self, blocks, logits_path=None):
                result = super().evaluate(blocks, logits_path)
                if self.sweeps == 2:
                    raise RuntimeError("deliberate post-forward failure")
                return result

        previous = copy.deepcopy(self.model.state_dict())
        evaluator = FailAfterSecondSweep(self.model, batch_size=2)
        with self.assertRaisesRegex(RuntimeError, "post-forward failure"):
            measure_sensitivity(self.quantizer, evaluator, self.calibration, self.output / "failure")
        self.assertEqual(evaluator.sweeps, 2)
        self.assertEqual(self.quantizer.config, dict.fromkeys(self.quantizer.names, 4))
        self.assert_state_equal(previous)

    def test_unused_shared_sensitivity_cost_is_zero(self):
        sensitivity = self.sensitivity()
        before = self.evaluator.sweeps
        result = optimize(
            self.quantizer,
            self.evaluator,
            self.calibration,
            self.validation,
            self.output / "no_iterations",
            budget_bytes=self.quantizer.model_bytes(),
            initial_sensitivity=sensitivity,
            max_iterations=0,
        )
        self.assertEqual(result["shared_sensitivity_sweeps"], 0)
        self.assertEqual(result["sweeps"], 1)
        self.assertEqual(self.evaluator.sweeps, before + 1)

    def test_foreign_calibration_cache_recomputed_and_exhaustive_rejected(self):
        sensitivity = self.sensitivity()
        foreign = self.calibration.roll(1, dims=1)
        with self.assertRaisesRegex(ValueError, "calibration blocks"):
            exhaustive_pairs(
                sensitivity, self.quantizer, self.evaluator, foreign, self.quantizer.model_bytes()
            )
        before = self.evaluator.sweeps
        result = optimize(
            self.quantizer,
            self.evaluator,
            foreign,
            self.validation,
            self.output / "foreign_cache",
            budget_bytes=self.quantizer.model_bytes(),
            initial_sensitivity=sensitivity,
            max_iterations=1,
            top_k=1,
        )
        self.assertEqual(result["shared_sensitivity_sweeps"], 0)
        self.assertEqual(result["sweeps"], 1 + 7 + 1)
        self.assertEqual(self.evaluator.sweeps, before + 9)

    def test_invalid_options_rejected_before_forward(self):
        for batch_size in (0, -1, 1.5, True):
            with self.subTest(batch_size=batch_size), self.assertRaises(ValueError):
                Evaluator(self.model, batch_size=batch_size)
        for options in (
            {"names": []},
            {"names": ["missing"]},
            {"names": ["first", "first"]},
            {"min_improvement": -1},
            {"method": "unknown"},
            {"top_k": 1.5},
            {"max_iterations": -1},
            {"max_cache_gb": 0},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                optimize(
                    self.quantizer,
                    self.evaluator,
                    self.calibration,
                    self.validation,
                    self.output / "invalid",
                    budget_bytes=self.quantizer.model_bytes(),
                    **options,
                )
        self.assertEqual(self.evaluator.sweeps, 0)
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(self.calibration.float())
        self.assertEqual(self.evaluator.sweeps, 0)

    def test_scoring_path_inputs_and_invalid_controls(self):
        baseline = np.arange(12, dtype=np.float64).reshape(3, 4)
        path = self.output / "scores.npy"
        np.save(path, baseline)
        score = score_pair(path, baseline + 1, baseline - 1, [0, 1, 2])
        self.assertAlmostEqual(score.proposed, score.predicted_nll, places=12)
        for chunk_size in (0, -1, 1.5, True):
            with self.subTest(chunk_size=chunk_size), self.assertRaises(ValueError):
                score_pair(baseline, baseline, baseline, [0, 1, 2], chunk_size)
        for targets in ([0.5, 1, 2], [-1, 1, 2], [4, 1, 2]):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                score_pair(baseline, baseline, baseline, targets)
        invalid = baseline.copy()
        invalid[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            score_pair(invalid, baseline, baseline, [0, 1, 2])
        with self.assertRaises(ValueError):
            prediction_metrics([], top_k=0)


if __name__ == "__main__":
    unittest.main()
