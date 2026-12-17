"""Offline CPU integration tests with an untrained transformer and synthetic inputs."""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from adaptive_quant.cli import main
from adaptive_quant.data import prepare_data
from adaptive_quant.evaluation import Evaluator
from adaptive_quant.experiment import run_experiment
from adaptive_quant.models import load_model
from adaptive_quant.quantization import apply_export


def engineering_config():
    return {
        "seed": 73,
        "threads": 1,
        "model": {
            "kind": "demo",
            "device": "cpu",
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "max_length": 16,
            "train_steps": 0,
        },
        "dataset": {"name": "synthetic", "seq_len": 5, "samples": 2},
        "batch_size": 2,
        "group_size": 4,
        "search": {
            "matrix_names": [f"model.layers.0.self_attn.{name}_proj" for name in ("q", "k", "v")],
            "methods": ["additive", "direct_vector", "proposed"],
            "budget_ratios": [1.0, 0.1],
            "max_iterations": 1,
            "top_k": 2,
        },
        "pair_validation": {"max_matrices": 3, "trials": 2},
        "quality_tolerance_nll": 0.1,
        "max_cache_gb": 0.1,
        "export_model": True,
    }


class PipelineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        self.temporary = tempfile.TemporaryDirectory(prefix="adaptive-quant-engineering-test-")
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(torch.set_num_threads, self.previous_threads)

    def test_end_to_end_artifacts_metrics_export_and_completed_guard(self):
        config = engineering_config()
        preserved = copy.deepcopy(config)
        out = self.directory / "run"
        results = run_experiment(config, out)
        self.assertEqual(config, preserved, "Experiment execution must not mutate caller configuration")
        self.assertEqual(json.loads((out / "config.json").read_text()), preserved)
        self.assertEqual(json.loads((out / "results.json").read_text()), results)
        self.assertNotIn("created_utc", results)
        self.assertGreater(results["wall_seconds"], 0)
        self.assertEqual(results["model"]["kind"], "demo")
        self.assertFalse(results["model"]["pretrained"])
        self.assertEqual(results["searched_matrix_count"], 3)
        self.assertEqual(results["quantized_matrix_count"], 7)
        self.assertEqual([row["method"] for row in results["baselines"]], ["FP32", "W5", "W4", "W3"])
        self.assertEqual(len(results["searches"]), 6)
        self.assertEqual(results["shared_sensitivity_sweeps"], 7)
        baseline_sizes = [row["size_bytes"] for row in results["baselines"]]
        self.assertEqual(baseline_sizes, sorted(baseline_sizes, reverse=True))
        for row in results["baselines"]:
            self.assertEqual(row["tokens"], 10)
            self.assertGreater(row["tokens_per_second"], 0)
            self.assertIsNone(row["peak_vram_bytes"])
            self.assertGreater(row["perplexity"], 0)
        for method in ("proposed", "additive", "direct_vector"):
            self.assertEqual(results["pair_series"][method]["trials"], 2)
        for trial in results["pair_trials"]:
            self.assertEqual(len(trial["pairs"]), 6)
            self.assertEqual(trial["actual_pair_sweeps"], 6)
            for row in trial["pairs"]:
                self.assertAlmostEqual(row["proposed"], row["predicted_nll"], places=10)
        successful = [row for row in results["searches"] if row["status"] != "infeasible"]
        self.assertEqual(len(successful), 3)
        for row in successful:
            self.assertLessEqual(row["size_bytes"], row["budget_bytes"])
            self.assertEqual(row["total_selection_sweeps"], row["sweeps"] + row["shared_sensitivity_sweeps"])
            self.assertGreaterEqual(row["total_selection_seconds"], row["search_seconds"])
            self.assertEqual(row["test"]["tokens"], 10)
            for name, bits in row["config"].items():
                if name not in config["search"]["matrix_names"]:
                    self.assertEqual(bits, 4)
        for row in results["searches"]:
            if row["status"] == "infeasible":
                self.assertNotIn("test", row)
                self.assertEqual(row["sweeps"], 0)
        # One warmup, eight baseline split sweeps, initial sensitivity, another
        # trial sensitivity, exhaustive pairs, then each successful search/test.
        expected_sweeps = 1 + 8 + 7 + 7 + 12 + sum(row["sweeps"] + 1 for row in successful)
        self.assertEqual(results["total_sweeps"], expected_sweeps)
        self.assertEqual(results["forward_batches"], expected_sweeps)
        quality = results["quality_constrained"]
        threshold = results["baselines"][0]["validation_loss"] + quality["maximum_nll_increase"]
        eligible = [row for row in quality["candidates"] if row["validation_loss"] <= threshold]
        self.assertIn(quality["selected"], eligible)
        self.assertEqual(quality["selected"]["size_bytes"], min(row["size_bytes"] for row in eligible))
        self.assertEqual(set(quality["per_method"]), {"uniform", "additive", "direct_vector", "proposed"})
        for family in quality["per_method"].values():
            if family["selected"] is not None:
                self.assertLessEqual(family["selected"]["validation_loss"], threshold)
                self.assertGreater(family["eligible_candidates"], 0)
            else:
                self.assertEqual(family["eligible_candidates"], 0)

        proposed = next(row for row in successful if row["method"] == "proposed")
        exported = Path(proposed["export_path"])
        self.assertTrue(exported.is_file())
        self.assertEqual(exported.stat().st_size, proposed["serialized_bytes"])
        reloaded, _, _ = load_model(config)
        self.assertEqual(apply_export(reloaded, exported), proposed["config"])
        test = torch.load(out / "data" / "test.pt", weights_only=True)
        reloaded_metrics = Evaluator(reloaded, batch_size=2).evaluate(test)
        self.assertAlmostEqual(reloaded_metrics.loss, proposed["test"]["loss"], places=7)

        self.assertEqual(json.loads((out / "run_status.json").read_text()), {"status": "completed"})
        for artifact in ("baselines.csv", "sensitivity.csv", "pairs_trial_000.csv", "pairs_trial_001.csv"):
            with self.subTest(artifact=artifact), (out / artifact).open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4 if artifact == "baselines.csv" else 6)
        before = (out / "results.json").read_bytes()
        with self.assertRaises(FileExistsError):
            run_experiment(config, out)
        self.assertEqual((out / "results.json").read_bytes(), before)

    def test_prepare_cli_respects_local_tokenizer_settings(self):
        config = engineering_config()
        _, tokenizer, _ = load_model(config)
        config["model"] = {"name": "local-checkpoint", "revision": "fixture", "local_files_only": True}
        config_path = self.directory / "config.json"
        config_path.write_text(json.dumps(config))
        out = self.directory / "prepared"
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer) as load:
            main(["prepare", "--config", str(config_path), "--output", str(out)])
        load.assert_called_once_with(
            "local-checkpoint", revision="fixture", cache_dir=None, local_files_only=True
        )
        self.assertTrue((out / "data_manifest.json").is_file())
        self.assertFalse((out / "results.json").exists())

    def test_run_cli_records_failure_without_marking_run_complete(self):
        config = engineering_config()
        config["search"]["matrix_names"] = ["unknown"]
        config_path = self.directory / "config.json"
        config_path.write_text(json.dumps(config))
        out = self.directory / "failed"
        with self.assertRaisesRegex(ValueError, "Unknown search matrices"):
            main(["run", "--config", str(config_path), "--output", str(out)])
        status = json.loads((out / "run_status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertFalse(status["measurements_available"])
        self.assertFalse((out / "results.json").exists())

    def test_prepared_trial_advances_calibration_only_and_preserves_input_config(self):
        # A practical prepared corpus may have more calibration than validation
        # blocks. Pair trials must not consume unneeded validation/test blocks.
        config = engineering_config()
        config["search"]["methods"] = ["proposed"]
        config["search"]["budget_ratios"] = [1.0]
        config["search"]["max_iterations"] = 0
        _, tokenizer, _ = load_model(config)
        source_config = copy.deepcopy(config)
        source_config["dataset"]["samples"] = {"calibration": 5, "validation": 2, "test": 2}
        source = self.directory / "prepared"
        prepared = prepare_data(source_config, tokenizer, source)
        config["dataset"]["prepared_dir"] = str(source)
        config["dataset"]["skip_blocks"] = {"calibration": 1, "validation": 0, "test": 0}
        preserved = copy.deepcopy(config)
        out = self.directory / "prepared_run"
        results = run_experiment(config, out)
        self.assertEqual(config, preserved)
        self.assertEqual(len(results["pair_trials"]), 2)
        initial = torch.load(out / "data" / "calibration.pt", weights_only=True)
        trial = torch.load(out / "data" / "trial_001" / "calibration.pt", weights_only=True)
        torch.testing.assert_close(initial, prepared["calibration"][1:3], atol=0, rtol=0)
        torch.testing.assert_close(trial, prepared["calibration"][3:5], atol=0, rtol=0)
        self.assertFalse(torch.equal(initial, trial))
        for split in ("validation", "test"):
            saved = torch.load(out / "data" / "trial_001" / f"{split}.pt", weights_only=True)
            torch.testing.assert_close(saved, prepared[split], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
