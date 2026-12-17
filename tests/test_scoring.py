import unittest

import numpy as np

from adaptive_quant.scoring import prediction_metrics, score_pair, score_pair_grid, score_direct_grid


class ScoringTests(unittest.TestCase):
    def test_bulk_rejects_noninteger_and_out_of_vocabulary_targets(self):
        base = np.zeros((2, 3))
        for targets in ([0.9, 1.0], [True, False], [0j, 1j], [-1, 0], [0, 3]):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                score_pair_grid(base, [base], [base], targets)

    def test_bulk_rejects_invalid_chunk_sizes(self):
        base = np.zeros((2, 3))
        for token_chunk in (True, 1.5, 0, -1):
            with self.subTest(token_chunk=token_chunk), self.assertRaises(ValueError):
                score_pair_grid(base, [base], [base], [0, 1], token_chunk=token_chunk)

    def test_bulk_scores_match_independent_logsumexp_for_every_pair(self):
        rng = np.random.default_rng(16)
        base = rng.normal(size=(11, 17))
        down = [base + rng.normal(size=base.shape) * 0.3 for _ in range(3)]
        up = [base + rng.normal(size=base.shape) * 0.1 for _ in range(4)]
        targets = rng.integers(0, 17, 11)
        grid = score_pair_grid(base, down, up, targets, token_chunk=3)
        direct = score_direct_grid(base, down, up, token_chunk=3)
        proposed_only = score_pair_grid(base, down, up, targets, token_chunk=3, include_direct=False)
        self.assertNotIn("direct_vector", proposed_only)
        for i, left in enumerate(down):
            for j, right in enumerate(up):
                exact = score_pair(base, left, right, targets).to_dict()
                for name, values in grid.items():
                    self.assertAlmostEqual(values[i, j], exact[name], places=11)
                self.assertAlmostEqual(direct["direct_vector"][i, j], exact["direct_vector"], places=11)
                self.assertAlmostEqual(proposed_only["proposed"][i, j], exact["proposed"], places=11)

    def test_direct_grid_rejects_nonfinite_inputs(self):
        base = np.zeros((2, 3))
        for value in (np.nan, np.inf, -np.inf):
            invalid = base.copy()
            invalid[0, 0] = value
            for arrays in ((invalid, [base], [base]), (base, [invalid], [base]), (base, [base], [invalid])):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                    score_direct_grid(*arrays)

    def test_direct_grid_rejects_invalid_shapes_and_chunks(self):
        for base in (np.zeros(()), np.zeros(2), np.zeros((0, 3)), np.zeros((2, 0))):
            with self.subTest(shape=base.shape), self.assertRaises(ValueError):
                score_direct_grid(base, [base], [base])
        base = np.zeros((2, 3))
        for token_chunk in (True, 1.5, 0, -1):
            with self.subTest(token_chunk=token_chunk), self.assertRaises(ValueError):
                score_direct_grid(base, [base], [base], token_chunk=token_chunk)

    def test_bulk_extreme_logits_fallback(self):
        base = np.array([[0.0, 0.0]])
        left, right = np.array([[2000.0, -2000.0]]), np.array([[-2000.0, 2000.0]])
        grid = score_pair_grid(base, [left], [right], [0])
        exact = score_pair(base, left, right, [0])
        self.assertAlmostEqual(grid["proposed"][0, 0], exact.proposed, places=10)

    def test_bulk_subnormal_nonzero_product_fallback(self):
        base = np.array([[0.0, 0.0]])
        # exp(-744) remains positive in float64, but has poor relative accuracy.
        left, right = np.array([[372.0, -372.0]]), np.array([[-372.0, 372.0]])
        grid = score_pair_grid(base, [left], [right], [0])
        exact = score_pair(base, left, right, [0])
        self.assertAlmostEqual(grid["proposed"][0, 0], exact.proposed, places=10)

    def test_exact_identity_and_compensation(self):
        rng = np.random.default_rng(42)
        base = rng.normal(size=(11, 17))
        delta = rng.normal(size=base.shape) * 0.1
        targets = rng.integers(0, 17, 11)
        score = score_pair(base, base + delta, base - delta, targets, chunk_size=3)
        self.assertAlmostEqual(score.proposed, score.predicted_nll, places=12)
        self.assertAlmostEqual(score.direct_vector, 0, places=12)
        self.assertLess(score.mean_log_compensation, 0)

    def test_extreme_logits_stay_finite(self):
        base = np.array([[1000.0, -1000.0, 0.0], [-900.0, 900.0, 0.0]])
        score = score_pair(base, base + 3, base - 4, [0, 1])
        self.assertTrue(np.isfinite(score.proposed))
        self.assertAlmostEqual(score.proposed, score.predicted_nll)

    def test_direct_vector_not_nll(self):
        base = np.array([[1.0, 0.0, -1.0]])
        score = score_pair(base, base + 100, base, [0])
        self.assertAlmostEqual(score.mean_log_compensation, 0)
        self.assertAlmostEqual(score.direct_vector, 30000)
        self.assertLess(score.proposed, 1)

    def test_rank_metrics_and_undefined_correlation(self):
        rows = [
            dict(
                actual_loss=float(i),
                proposed=float(i),
                additive=float(i),
                direct_vector=float(i),
                predicted_nll=float(i),
            )
            for i in range(8)
        ]
        self.assertEqual(prediction_metrics(rows)["spearman"], 1)
        self.assertEqual(prediction_metrics(rows)["mae"], 0)
        self.assertTrue(prediction_metrics(rows)["top5_hit"])
        self.assertIsNone(prediction_metrics(rows, "direct_vector")["mae"])
        self.assertIsNone(prediction_metrics(rows[:1])["spearman"])

    def test_shapes_checked(self):
        with self.assertRaises(ValueError):
            score_pair(np.zeros((3, 4)), np.zeros((2, 4)), np.zeros((3, 4)), [1, 2, 3])
