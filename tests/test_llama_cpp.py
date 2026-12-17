"""Parser and process-boundary checks; these are not model benchmarks."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "llama_cpp_benchmark", Path(__file__).resolve().parents[1] / "scripts/llama_cpp_benchmark.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class LlamaCppChecks(unittest.TestCase):
    def cleanup_fixture(self, directory):
        root = Path(directory)
        out, source = root / "output", root / "original_hf"
        out.mkdir()
        source.mkdir()
        (source / "original.safetensors").write_bytes(b"original weights")
        args = MODULE.parser().parse_args(
            [
                "--llama-dir",
                str(root / "llama.cpp"),
                "--hf-model",
                str(source),
                "--calibration-file",
                str(root / "cal.txt"),
                "--test-file",
                str(root / "test.txt"),
                "--output",
                str(out),
                "--f16-path",
                str(root / "external-f16.gguf"),
                "--remove-gguf-after",
            ]
        )
        paths = {
            "FP16": args.f16_path,
            "Q4_K_M": out / "model-Q4_K_M.gguf",
            "automatic": out / "model-auto.gguf",
        }
        result = {"status": "completed", "variants": {}}
        for variant, path in paths.items():
            path.write_bytes(variant.encode())
            result["variants"][variant] = {"model_path": str(path), "file_size_bytes": path.stat().st_size}
        return args, result, paths

    def test_completed_cleanup_persists_all_hashes_before_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            args, result, paths = self.cleanup_fixture(directory)
            output_json = args.output / "results.json"
            actual_unlink = Path.unlink

            def observed_unlink(path, *positional, **kwargs):
                evidence = json.loads(output_json.read_text())
                self.assertEqual(evidence["status"], "completed")
                self.assertEqual(len(evidence["cleanup"]["artifacts"]), 3)
                for artifact in evidence["cleanup"]["artifacts"]:
                    self.assertEqual(len(artifact["sha256"]), 64)
                    self.assertGreater(artifact["file_size_bytes"], 0)
                return actual_unlink(path, *positional, **kwargs)

            with mock.patch.object(Path, "unlink", observed_unlink):
                MODULE.remove_generated_models(args, result, output_json)
            self.assertTrue(all(not path.exists() for path in paths.values()))
            self.assertEqual(result["cleanup"]["status"], "completed")
            self.assertEqual(set(result["cleanup"]["removed_paths"]), {str(path) for path in paths.values()})
            self.assertEqual((args.hf_model / "original.safetensors").read_bytes(), b"original weights")

    def test_failed_measurements_preserve_generated_models(self):
        with tempfile.TemporaryDirectory() as directory:
            args, result, paths = self.cleanup_fixture(directory)
            result["status"] = "failed"
            with self.assertRaisesRegex(ValueError, "only be removed"):
                MODULE.remove_generated_models(args, result, args.output / "results.json")
            self.assertTrue(all(path.exists() for path in paths.values()))

    def test_cleanup_refuses_source_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            args, result, paths = self.cleanup_fixture(directory)
            original = args.hf_model / "original.safetensors"
            args.f16_path = original
            result["variants"]["FP16"].update(
                model_path=str(original), file_size_bytes=original.stat().st_size
            )
            with self.assertRaisesRegex(ValueError, "source Hugging Face"):
                MODULE.remove_generated_models(args, result, args.output / "results.json")
            self.assertTrue(all(path.exists() for path in paths.values()))
            self.assertEqual(original.read_bytes(), b"original weights")

    def test_only_final_perplexity_is_accepted(self):
        result = MODULE.parse_perplexity("[1] 99.0\nFinal estimate: PPL = 8.1250 +/- 0.25000\n")
        self.assertEqual(result["perplexity"], 8.125)
        self.assertEqual(result["reported_uncertainty"], 0.25)
        for text in ("[1] 12.5", "Final estimate: PPL = nan", "Final estimate: PPL = 0"):
            with self.assertRaises(ValueError):
                MODULE.parse_perplexity(text)

    def test_bench_json_keeps_measurements_without_calendar_time(self):
        rows = [{"avg_ts": 3.5, "n_prompt": 0, "n_gen": 32, "build_commit": "abc"}]
        raw = [dict(row, test_time="unused") for row in rows]
        self.assertEqual(MODULE.parse_bench_json("[info] loaded\n" + json.dumps(raw)), rows)
        self.assertEqual(MODULE.parse_bench_json(json.dumps(rows)), rows)
        with self.assertRaises(ValueError):
            MODULE.parse_bench_json('[{"avg_ts": NaN}]')

    def test_help_checks_whole_flags(self):
        self.assertTrue(MODULE.supports_flag(" -m, --model <file>", "-m"))
        self.assertFalse(MODULE.supports_flag("--model-draft file", "--model"))
        self.assertFalse(MODULE.supports_flag("--target-size-other", "--target-size"))

    def test_path_metacharacters_remain_one_argument(self):
        args = MODULE.parser().parse_args(
            [
                "--llama-dir",
                "/tmp/check out",
                "--hf-model",
                "/tmp/model;$(echo nope)",
                "--calibration-file",
                "/tmp/cal.txt",
                "--test-file",
                "/tmp/test.txt",
                "--output",
                "/tmp/results with spaces",
                "--f16-path",
                "/tmp/ram disk/source.gguf",
                "--threads",
                "7",
                "--dry-run",
            ]
        )
        commands = MODULE.build_commands(args, baseline_bytes=12345678)
        self.assertEqual(commands[0]["argv"][2], "/tmp/model;$(echo nope)")
        auto = next(c for c in commands if c["stage"] == "quantize_auto")
        self.assertEqual(auto["argv"][auto["argv"].index("--target-size") + 1], "12345678")
        self.assertEqual(auto["argv"][-2:], ["F16", "7"])
        self.assertEqual(commands[0]["artifact"], "/tmp/ram disk/source.gguf")
        self.assertIn("/tmp/ram disk/source.gguf", auto["argv"])
        imatrix = next(c for c in commands if c["stage"] == "imatrix")
        self.assertIn("/tmp/cal.txt", imatrix["argv"])
        self.assertNotIn("/tmp/test.txt", imatrix["argv"])
        self.assertLess(
            next(i for i, c in enumerate(commands) if c["stage"] == "bench_Q4_K_M"), commands.index(auto)
        )
        self.assertEqual(len(commands), 10)
        self.assertFalse(any(c["stage"].startswith("validation_") for c in commands))

    def test_validation_commands_are_separate_and_test_commands_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.cleanup_fixture(directory)
            baseline = MODULE.build_commands(args)
            args.validation_file = Path(directory) / "validation.txt"
            commands = MODULE.build_commands(args)
            validation = [c for c in commands if c["stage"].startswith("validation_perplexity_")]
            self.assertEqual([c["variant"] for c in validation], ["FP16", "Q4_K_M", "automatic"])
            self.assertEqual([c for c in commands if c not in validation], baseline)
            for command in validation:
                self.assertEqual(command["argv"][command["argv"].index("-f") + 1], str(args.validation_file))

    def test_validation_result_does_not_overwrite_test_perplexity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.gguf"
            model.write_bytes(b"generated test fixture")
            stdout, stderr = root / "stdout", root / "stderr"
            stderr.write_text("")
            row = {}
            for name, value, seconds in (("perplexity_FP16", 10, 4), ("validation_perplexity_FP16", 20, 2)):
                stdout.write_text(f"Final estimate: PPL = {value}.0000 +/- 0.1\n")
                MODULE.store_perplexity_result(
                    row,
                    {"stage": name, "argv": ["tool", "-m", str(model)]},
                    {"stdout": str(stdout), "stderr": str(stderr), "elapsed_seconds": seconds},
                )
            self.assertEqual(row["perplexity"], 10)
            self.assertEqual(row["validation_perplexity"], 20)
            self.assertEqual(row["perplexity_elapsed_seconds"], 4)
            self.assertEqual(row["validation_perplexity_elapsed_seconds"], 2)
            self.assertEqual(row["nll_from_reported_ppl"], math.log(10))
            self.assertEqual(row["validation_nll_from_reported_ppl"], math.log(20))

    def test_quality_and_size_selection_use_only_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.cleanup_fixture(directory)
            args.validation_file = Path(directory) / "validation.txt"
            args.target_size = "4015792128"
            variants = {}
            for method, size, validation in (
                ("FP16", 13_500_000_000, 2.0),
                ("Q4_K_M", 4_100_000_000, 2.05),
                ("automatic", 4_015_000_000, 2.2),
            ):
                variants[method] = {
                    "file_size_bytes": size,
                    "validation_nll_from_reported_ppl": validation,
                    "validation_perplexity": math.exp(validation),
                    "perplexity": 100,
                    "nll_from_reported_ppl": math.log(100),
                }
            selected = MODULE.summarize_selection(args, variants)
            self.assertEqual(selected["quality_constrained"]["selected"]["method"], "Q4_K_M")
            self.assertEqual(selected["size_constrained"]["selected"]["method"], "automatic")
            self.assertIsNone(selected["quality_constrained"]["per_method"]["automatic"]["selected"])
            self.assertEqual(selected["size_constrained"]["budget_bytes"], 4015792128)
            q4 = next(row for row in selected["size_constrained"]["candidates"] if row["method"] == "Q4_K_M")
            self.assertFalse(q4["within_size_budget"])
            variants["automatic"].update(perplexity=1.0, nll_from_reported_ppl=0.0)
            variants["Q4_K_M"].update(perplexity=1e10, nll_from_reported_ppl=math.log(1e10))
            again = MODULE.summarize_selection(args, variants)
            self.assertEqual(again["quality_constrained"]["selected"]["method"], "Q4_K_M")
            self.assertEqual(again["size_constrained"]["selected"]["method"], "automatic")
            args.validation_file = None
            without_validation = MODULE.summarize_selection(args, variants)
            self.assertIsNone(without_validation["quality_constrained"]["selected"])
            self.assertIsNone(without_validation["size_constrained"]["selected"])

    def test_validation_cannot_reuse_calibration_or_test_file(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.cleanup_fixture(directory)
            (args.hf_model / "config.json").write_text("{}")
            args.calibration_file.write_text("calibration document")
            args.test_file.write_text("test document")
            args.validation_file = Path(directory) / "validation.txt"
            for source in (args.calibration_file, args.test_file):
                args.validation_file.write_bytes(source.read_bytes())
                with self.assertRaisesRegex(ValueError, "identical"):
                    MODULE.validate_inputs(args)
            args.validation_file.write_text("validation document")
            self.assertIn("validation_file", MODULE.validate_inputs(args))

    def test_quality_tolerance_must_be_nonnegative_and_finite(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.cleanup_fixture(directory)
            self.assertEqual(args.quality_tolerance_nll, 0.1)
            for value in (-0.1, float("nan"), float("inf")):
                args.quality_tolerance_nll = value
                with self.assertRaisesRegex(ValueError, "quality-tolerance"):
                    MODULE.validate_options(args)
            args.quality_tolerance_nll = 0
            MODULE.validate_options(args)

    def test_hf_bridge_is_after_native_measurements_with_exact_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.cleanup_fixture(directory)
            args.hf_evaluation_config = Path(directory) / "run.json"
            with self.assertRaisesRegex(ValueError, "supplied together"):
                MODULE.validate_options(args)
            args.hf_evaluation_data_dir = Path(directory) / "prepared"
            args.target_size = "4015792128"
            MODULE.validate_options(args)
            commands = MODULE.build_commands(args)
            hook = commands[-1]
            self.assertEqual(hook["stage"], "hf_equivalent")
            self.assertEqual(commands[-2]["stage"], "bench_automatic")
            self.assertEqual(hook["argv"][0], sys.executable)
            self.assertEqual(hook["argv"][hook["argv"].index("--budget-bytes") + 1], "4015792128")
            self.assertEqual(hook["argv"].count("--gguf"), 3)
            self.assertIn(f"FP16={args.f16_path}", hook["argv"])
            self.assertEqual(hook["artifact"], str(args.output / "hf_equivalent.json"))

    def test_failed_hf_bridge_keeps_gguf_and_fails_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args, _, _ = self.cleanup_fixture(directory)
            args.output = root / "new_run"
            args.f16_path = root / "new-f16.gguf"
            args.hf_evaluation_config = root / "config.json"
            args.hf_evaluation_data_dir = root / "prepared"
            commands = {stage["stage"]: stage for stage in MODULE.build_commands(args)}

            def fake_stage(argv, prefix, timeout, max_log_bytes):
                stage = commands[prefix.name]
                stdout, stderr = Path(str(prefix) + ".stdout.txt"), Path(str(prefix) + ".stderr.txt")
                if "artifact" in stage:
                    artifact = Path(stage["artifact"])
                    artifact.write_bytes(
                        b'{"status":"failed","error":"identity mismatch"}'
                        if stage["stage"] == "hf_equivalent"
                        else b"generated model"
                    )
                text = (
                    '[{"avg_ts":12.5}]'
                    if stage["stage"].startswith("bench_")
                    else "Final estimate: PPL = 10.0000\n"
                )
                stdout.write_text(text)
                stderr.write_text("")
                return {
                    "status": "completed",
                    "returncode": 0,
                    "elapsed_seconds": 0.01,
                    "stdout": str(stdout),
                    "stderr": str(stderr),
                }

            with (
                mock.patch.object(MODULE, "validate_inputs", return_value={}),
                mock.patch.object(MODULE, "preflight"),
                mock.patch.object(MODULE, "run_command", side_effect=fake_stage),
                mock.patch.object(MODULE.shutil, "disk_usage", return_value=mock.Mock(free=100 * 1024**3)),
                mock.patch.object(MODULE, "remove_generated_models") as cleanup,
            ):
                self.assertEqual(MODULE.execute(args), 1)
                cleanup.assert_not_called()
            outcome = json.loads((args.output / "results.json").read_text())
            self.assertEqual(outcome["status"], "failed")
            self.assertEqual(outcome["cleanup"]["status"], "skipped_incomplete_measurements")
            self.assertTrue(args.f16_path.is_file())
            self.assertTrue((args.output / "model-Q4_K_M.gguf").is_file())
            self.assertTrue((args.output / "model-auto.gguf").is_file())

    def test_process_timeout_and_raw_output_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "stage"
            record = MODULE.run_command(
                [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(20)"],
                prefix,
                0.5,
            )
            self.assertEqual(record["status"], "timeout")
            self.assertIn("started", Path(record["stdout"]).read_text())
            self.assertIsNotNone(record["returncode"])

    def test_both_raw_logs_are_visible_before_process_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "live"
            release = Path(directory) / "release"
            script = (
                "import pathlib, sys, time\n"
                "print('stdout progress', flush=True)\n"
                "print('stderr progress', file=sys.stderr, flush=True)\n"
                "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)\n"
            )
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    MODULE.run_command, [sys.executable, "-c", script, str(release)], prefix, 10
                )
                try:
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        visible = all(
                            Path(str(prefix) + f".{stream}.txt").is_file()
                            and Path(str(prefix) + f".{stream}.txt").read_bytes() == message
                            for stream, message in (
                                ("stdout", b"stdout progress\n"),
                                ("stderr", b"stderr progress\n"),
                            )
                        )
                        if visible:
                            break
                        time.sleep(0.01)
                    self.assertTrue(visible, "Both logs must be readable while the child is still running")
                    self.assertFalse(future.done())
                finally:
                    release.touch()
                    record = future.result(timeout=12)
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["stdout_bytes_seen"], len(b"stdout progress\n"))
            self.assertEqual(record["stderr_bytes_seen"], len(b"stderr progress\n"))

    def test_log_budget_drains_without_blocking_child(self):
        with tempfile.TemporaryDirectory() as directory:
            record = MODULE.run_command(
                [sys.executable, "-c", "print('x' * 200000)"],
                Path(directory) / "large",
                5,
                max_log_bytes=1024,
            )
            self.assertEqual(record["status"], "completed")
            self.assertTrue(record["stdout_truncated"])
            self.assertEqual(Path(record["stdout"]).stat().st_size, 1024)
            self.assertEqual(record["stdout_bytes_seen"], 200001)


if __name__ == "__main__":
    unittest.main()
