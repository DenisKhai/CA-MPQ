"""Offline checks for saved scores and CSV exports."""

import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.metrics import matches_source, validate_metric
from scripts.summarize_inference import verify_native_sources, verify_packed_sources
from scripts.verify_results import WEIGHTS, verify_assignment, verify_comparisons, verify_csv


class MeasurementChecks(unittest.TestCase):
    def test_source_requires_exact_digest_and_local_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scripts/run.py"
            source.parent.mkdir()
            source.write_bytes(b"v1")
            recorded = hashlib.sha256(b"v1").hexdigest()
            self.assertTrue(matches_source(root, "scripts/run.py", recorded))
            for path in (source, "scripts/../scripts/run.py", ""):
                self.assertFalse(matches_source(root, path, recorded))
            source.write_bytes(b"v2")
            self.assertFalse(matches_source(root, "scripts/run.py", recorded))

    def test_assignment_checks_mixed_matrix_sizes_and_missing_bits(self):
        config = dict.fromkeys(WEIGHTS, 4)
        config["model.layers.0.mlp.up_proj"] = 5
        row = {
            "endpoints_bits": 8,
            "payload_bytes": 1000000000 + 4096 * 11008 // 8,
            "config_sha256": hashlib.sha256(("8:" + "".join(map(str, config.values()))).encode()).hexdigest(),
        }
        counts, weights = verify_assignment(config, row, 1000000000)
        self.assertEqual(counts, {"3": 0, "4": 223, "5": 1})
        self.assertEqual(weights["5"], 4096 * 11008)
        with self.assertRaisesRegex(ValueError, "Size disagrees"):
            verify_assignment(config, row, 1000000001)
        with self.assertRaisesRegex(ValueError, "Tested layout changed"):
            verify_assignment(dict.fromkeys(WEIGHTS, 4), row, 1000000000)
        with self.assertRaisesRegex(ValueError, "Invalid bit width"):
            verify_assignment(dict.fromkeys(WEIGHTS, 2), row, 1000000000)
        config.popitem()
        with self.assertRaisesRegex(ValueError, "projection set"):
            verify_assignment(config, row, 1000000000)

    def test_archived_timing_logs_must_agree_with_each_other_and_with_quality(self):
        sources = {
            "scripts/benchmark_packed_inference.py": "runner",
            "results/ca_mpq_v2/comparison.json": "quality",
            "data/ca_mpq_v2/pg19/data_manifest.json": "data",
        }
        verify_packed_sources(sources, sources.copy(), "quality", "data", archived=True)
        with self.assertRaisesRegex(ValueError, "differ across GPUs"):
            verify_packed_sources(sources, {}, "quality", "data", archived=True)
        for quality, data in (("bad", "data"), ("quality", "bad")):
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_packed_sources(sources, sources, quality, data, archived=True)
        with patch("scripts.summarize_inference.matches_source", return_value=False):
            with self.assertRaisesRegex(ValueError, "Benchmark input changed"):
                verify_packed_sources(sources, sources, "quality", "data")

    def test_gguf_timing_uses_the_same_weights_across_gpus(self):
        comparison = {
            "sources": {"results/ca_mpq_v2/pg19/automatic/frozen_automatic.json": {"sha256": "selection"}},
            "datasets": {
                "pg19": {
                    "rows": [
                        {"method": "GGUF_Automatic", "budget_ratio": 0.95, "bridge": {"sha256": "compressed"}}
                    ]
                }
            },
        }
        log = {
            "freeze_sha256": "selection",
            "rows": [{"method": "FP16", "model_sha256": "original", "gpu": i} for i in (0, 1)],
        }
        self.assertEqual(
            verify_native_sources(log, comparison, archived=True), {None: "original", 0.95: "compressed"}
        )
        log["rows"][1]["model_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "FP16 GGUF weights"):
            verify_native_sources(log, comparison, archived=True)

    def test_comparison_rejects_reversed_loss_and_incomplete_grid(self):
        rows = {
            ("adaptive_ca", 1.0): {"payload_bytes": 100, "test": {"loss": 1.5, "perplexity": math.exp(1.5)}},
            ("GPTQ_bank_W4", None): {
                "payload_bytes": 102,
                "test": {"loss": 1.6, "perplexity": math.exp(1.6)},
            },
        }
        comparison = {
            "method": "adaptive_ca",
            "reference": "GPTQ_bank_W4",
            "reference_budget_ratio": None,
            "budget_ratio": 1.0,
            "candidate_payload_bytes": 100,
            "reference_payload_bytes": 102,
            "delta_nll": 0.1,
            "ppl_difference": math.exp(1.5) - math.exp(1.6),
        }
        with self.assertRaisesRegex(ValueError, "Incorrect delta_nll"):
            verify_comparisons([comparison], rows)
        comparison["delta_nll"] = -0.1
        with self.assertRaisesRegex(ValueError, "Incomplete method comparisons"):
            verify_comparisons([comparison], rows)

    def test_validate_metric(self):
        metric = {"block_losses": [1.0, 3.0], "tokens": 1024, "loss": 2.0, "perplexity": math.exp(2)}
        validate_metric(metric, 2, "sample")
        for key, value in (
            ("block_losses", [1.0, math.nan]),
            ("block_losses", [2.0]),
            ("tokens", 1023),
            ("loss", 2.1),
            ("perplexity", math.exp(1.9)),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "sample"):
                validate_metric({**metric, key: value}, 2, "sample")

    def test_csv_requires_correct_values_columns_and_row_count(self):
        expected = [{"method": "FP16", "beta": None}, {"method": "CA-MPQ+", "beta": 0.95}]
        content = "method,beta\nFP16,\nCA-MPQ+,0.95\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv"
            path.write_text(content, encoding="utf-8")
            verify_csv(path, expected)
            for change in (
                content.replace("beta", "ratio"),
                content.replace("0.95", "0.9"),
                content.replace("FP16,\n", ""),
                content + "FP16,\n",
            ):
                path.write_text(change, encoding="utf-8")
                with self.subTest(content=change), self.assertRaisesRegex(ValueError, path.name):
                    verify_csv(path, expected)
