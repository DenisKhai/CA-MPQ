"""CPU tensor mapping checks; no Llama 2 inference or benchmark results."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from adaptive_quant.data import prepare_data
from adaptive_quant.evaluation import Evaluation
from adaptive_quant.models import TinyTokenizer
from adaptive_quant.quantization import QuantizedModel

SPEC = importlib.util.spec_from_file_location(
    "evaluate_gguf_hf", Path(__file__).resolve().parents[1] / "scripts/evaluate_gguf_hf.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
gguf = MODULE.gguf


class GGUFHFChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=32,
                tie_word_embeddings=False,
            )
        ).half()
        self.originals = {name: value.detach().clone() for name, value in self.model.named_parameters()}

    def write_fixture(
        self,
        path,
        *,
        skip=None,
        extra=False,
        corrupt=None,
        wrong_shape=None,
        quantized=False,
        padded_dimensions=False,
        nonunit_padding=None,
        transposed=None,
    ):
        writer = gguf.GGUFWriter(path, "llama")
        writer.add_block_count(1)
        writer.add_embedding_length(32)
        writer.add_head_count(4)
        writer.add_head_count_kv(2)
        names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, 1)
        expected = {}

        def add_tensor(name, data, **kwargs):
            if padded_dimensions:
                data = data.reshape((1,) * (4 - data.ndim) + data.shape)
            if name == nonunit_padding:
                data = np.repeat(data, 2, axis=0)
            writer.add_tensor(name, data, **kwargs)

        for hf_name, original in self.originals.items():
            name = names.get_name(hf_name, try_suffixes=(".weight",))
            if name == skip:
                continue
            values = original.float().numpy()
            if ".attn_q." in name or ".attn_k." in name:
                heads = 4 if ".attn_q." in name else 2
                # Independent forward transformation used by llama.cpp.
                values = (
                    values.reshape(heads, 2, values.shape[0] // heads // 2, -1)
                    .swapaxes(1, 2)
                    .reshape(values.shape)
                )
            if name == corrupt:
                values = values + 1
            if name == wrong_shape:
                values = values[:-1]
            if name == transposed:
                values = values.T.copy()
            if quantized and values.ndim == 2:
                kind = gguf.GGMLQuantizationType.Q8_0
                packed = gguf.quantize(values, kind)
                add_tensor(name, packed, raw_dtype=kind)
                reconstructed = gguf.dequantize(packed, kind)
                if ".attn_q." in name or ".attn_k." in name:
                    reconstructed = MODULE.reverse_qk_permutation(
                        reconstructed, 4 if ".attn_q." in name else 2
                    )
                expected[hf_name] = torch.tensor(reconstructed, dtype=torch.float16)
            else:
                # Native FP16 GGUF deliberately stores normalization in F32.
                values = values.astype(np.float32 if values.ndim == 1 else np.float16)
                add_tensor(name, values)
        if extra:
            writer.add_tensor("unexpected.weight", np.ones((32, 32), dtype=np.float16))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return expected

    def test_fp16_identity_full_mapping_and_parameter_identity(self):
        parameters = dict(self.model.named_parameters())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.gguf"
            self.write_fixture(path)
            result = MODULE.apply_gguf(self.model, path, require_fp16_identity=True)
            self.assertTrue(result["fp16_identity_verified"])
            self.assertEqual(result["parameter_tensors"], 12)
            self.assertEqual(result["tensor_types"], {"F16": 9, "F32": 3})
            self.assertEqual(result["file_size_bytes"], path.stat().st_size)
            self.assertLess(result["tensor_payload_bytes"], result["file_size_bytes"])
            for name, parameter in self.model.named_parameters():
                self.assertIs(parameter, parameters[name])
                self.assertTrue(torch.equal(parameter, self.originals[name]))

    def test_fp16_identity_mismatch_aborts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.gguf"
            self.write_fixture(path, corrupt="blk.0.attn_q.weight")
            with self.assertRaisesRegex(ValueError, "identity check failed"):
                MODULE.apply_gguf(self.model, path, require_fp16_identity=True)

    def test_padded_fp16_and_quantized_gguf_restore_vectors_matrices_and_qk(self):
        for quantized in (False, True):
            with self.subTest(quantized=quantized), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "padded.gguf"
                expected = self.write_fixture(path, quantized=quantized, padded_dimensions=True)
                reader = gguf.GGUFReader(path)
                self.assertTrue(all(len(tensor.shape) == 4 for tensor in reader.tensors))
                for tensor in reader.tensors:
                    decoded = gguf.dequantize(tensor.data, tensor.tensor_type)
                    self.assertEqual(decoded.ndim, 4)
                    self.assertEqual(tuple(tensor.shape[::-1]), decoded.shape)
                if quantized:
                    with torch.no_grad():
                        for parameter in self.model.parameters():
                            parameter.fill_(-42)
                result = MODULE.apply_gguf(self.model, path, require_fp16_identity=not quantized)
                self.assertEqual(result["fp16_identity_verified"], not quantized)
                for name, parameter in self.model.named_parameters():
                    self.assertTrue(torch.equal(parameter, expected.get(name, self.originals[name])), name)

    def test_nonunit_padding_and_transposed_shapes_fail_before_weight_changes(self):
        for quantized in (False, True):
            for options in (
                {"nonunit_padding": "token_embd.weight"},
                {"nonunit_padding": "output_norm.weight"},
                {"transposed": "blk.0.ffn_up.weight"},
            ):
                with self.subTest(quantized=quantized, **options), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "bad_padding.gguf"
                    self.write_fixture(path, quantized=quantized, padded_dimensions=True, **options)
                    with self.assertRaisesRegex(ValueError, "shape mismatch"):
                        MODULE.apply_gguf(self.model, path)
                    for name, parameter in self.model.named_parameters():
                        self.assertTrue(torch.equal(parameter, self.originals[name]), name)

    def test_coverage_and_shapes_fail_before_replacing_parameters(self):
        for options, message in (
            ({"skip": "output.weight"}, "coverage mismatch"),
            ({"extra": True}, "coverage mismatch"),
            ({"wrong_shape": "token_embd.weight"}, "shape mismatch"),
        ):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.gguf"
                self.write_fixture(path, **options)
                with self.assertRaisesRegex(ValueError, message):
                    MODULE.apply_gguf(self.model, path)
                for name, parameter in self.model.named_parameters():
                    self.assertTrue(torch.equal(parameter, self.originals[name]))

    def test_q8_variant_replaces_all_parameters_after_an_unrelated_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quantized.gguf"
            expected = self.write_fixture(path, quantized=True)
            with torch.no_grad():
                for parameter in self.model.parameters():
                    parameter.fill_(-42)
            result = MODULE.apply_gguf(self.model, path)
            self.assertFalse(result["fp16_identity_verified"])
            self.assertEqual(result["tensor_types"]["Q8_0"], 9)
            for name, parameter in self.model.named_parameters():
                self.assertTrue(torch.equal(parameter, expected.get(name, self.originals[name])))
            with self.assertRaisesRegex(ValueError, "contains quantized tensor"):
                MODULE.apply_gguf(self.model, path, require_fp16_identity=True)

    def test_qk_inverse_matches_transformers_and_forward_roundtrip_for_gqa(self):
        from transformers.modeling_gguf_pytorch_utils import LlamaTensorProcessor

        processor = LlamaTensorProcessor({"num_attention_heads": 4, "num_key_value_heads": 2})
        for heads, label, rows in ((4, "q", 32), (2, "k", 16)):
            original = np.arange(rows * 32, dtype=np.float32).reshape(rows, 32)
            permuted = (
                original.reshape(heads, 2, rows // heads // 2, 32).swapaxes(1, 2).reshape(original.shape)
            )
            actual = MODULE.reverse_qk_permutation(permuted, heads)
            np.testing.assert_array_equal(actual, original)
            transformed = processor.process(permuted, f"blk.0.attn_{label}.weight")
            np.testing.assert_array_equal(actual, transformed.weights)

    def test_exact_data_preserves_every_block_and_rejects_tampering(self):
        tokenizer = TinyTokenizer(32)
        config = {
            "dataset": {
                "name": "synthetic",
                "seq_len": 8,
                "samples": {"calibration": 2, "validation": 3, "test": 4},
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data"
            prepared = prepare_data(config, tokenizer, path)
            before = (path / "data_manifest.json").read_bytes()
            actual, manifest, evidence = MODULE.load_exact_data(path, tokenizer, config)
            self.assertEqual((path / "data_manifest.json").read_bytes(), before)
            self.assertEqual(manifest, prepared["manifest"])
            for split in MODULE.SPLITS:
                self.assertTrue(torch.equal(actual[split], prepared[split]))
                self.assertEqual(evidence["input_hashes"][split], manifest["splits"][split]["tensor_sha256"])
            changed = prepared["test"].clone()
            changed[0, 0] = (changed[0, 0] + 1) % 32
            torch.save(changed, path / "test.pt")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                MODULE.load_exact_data(path, tokenizer, config)

    def test_fp16_first_and_unique_labels_are_mandatory(self):
        with self.assertRaisesRegex(ValueError, "first --gguf must be FP16"):
            MODULE.parse_variants(["Q4_K_M=/tmp/example.gguf"])
        with self.assertRaisesRegex(ValueError, "labels must be unique"):
            MODULE.parse_variants(["FP16=/tmp/first.gguf", "FP16=/tmp/second.gguf"])

    def test_unknown_dequantizer_type_fails_before_weight_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.gguf"
            self.write_fixture(path)
            reader = gguf.GGUFReader(path)
            reader.tensors[0] = reader.tensors[0]._replace(tensor_type=gguf.GGMLQuantizationType.I8)
            with self.assertRaisesRegex(ValueError, "does not support I8"):
                MODULE.validate_tensor_mapping(self.model, reader)

    def test_preflight_failure_records_failed_status_without_loading_model(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(MODULE, "load_model") as loader:
            output = Path(directory) / "failed.json"
            with self.assertRaisesRegex(ValueError, "first --gguf must be FP16"):
                MODULE.main(
                    [
                        "--config",
                        "not-needed.json",
                        "--data-dir",
                        directory,
                        "--gguf",
                        "Q4_K_M=not-needed.gguf",
                        "--output",
                        str(output),
                    ]
                )
            loader.assert_not_called()
            self.assertEqual(json.loads(output.read_text())["status"], "failed")

    def packed_fixture(self, directory):
        wrapper = QuantizedModel(self.model, group_size=16)
        wrapper.set_config(dict.fromkeys(wrapper.names, 4))
        expected = {name: tensor.detach().clone() for name, tensor in self.model.state_dict().items()}
        path = wrapper.export(Path(directory) / "model.aq.pt")
        data = {"validation": torch.arange(8).reshape(2, 4), "test": torch.arange(4).reshape(1, 4)}
        reference = {
            "searches": [
                {
                    "export_path": str(path),
                    "config": wrapper.config.copy(),
                    "method": "proposed",
                    "budget_ratio": 1.0,
                    "size_bytes": wrapper.model_bytes(),
                    "validation_loss": 1.25,
                    "test": {"loss": 1.5, "tokens": 3},
                }
            ]
        }
        evaluator = Mock()
        evaluator.evaluate.side_effect = [
            Evaluation(1.25, float(np.exp(1.25)), 6, 1, 6, None),
            Evaluation(1.5, float(np.exp(1.5)), 3, 1, 3, None),
        ]
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.fill_(-42)
        return path, data, reference, evaluator, expected

    def test_packed_export_verification_replaces_all_weights_and_reuses_exact_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data, reference, evaluator, expected = self.packed_fixture(directory)
            result = MODULE.verify_packed_exports(
                self.model, evaluator, data, reference, reference_dir=Path(directory)
            )
            self.assertEqual(result["status"], "completed")
            row = result["exports"][0]
            self.assertTrue(row["reference_config_matches"])
            self.assertTrue(row["strict_state_coverage"])
            self.assertEqual(row["loss_differences"], {"validation": 0, "test": 0})
            self.assertEqual(row["serialized_bytes"], path.stat().st_size)
            self.assertEqual(row["sha256"], MODULE.file_hash(path))
            for name, tensor in self.model.state_dict().items():
                self.assertTrue(torch.equal(tensor, expected[name]), name)
            for call, split in zip(evaluator.evaluate.call_args_list, ("validation", "test")):
                self.assertIs(call.args[0], data[split])

    def test_packed_export_loss_mismatch_fails_and_records_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            _, data, reference, evaluator, _ = self.packed_fixture(directory)
            reference["searches"][0]["test"]["loss"] += 1e-4
            result = {}
            with self.assertRaisesRegex(ValueError, "test NLL differs"):
                MODULE.verify_packed_exports(
                    self.model, evaluator, data, reference, reference_dir=Path(directory), verification=result
                )
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["exports"][0]["status"], "failed")
            self.assertAlmostEqual(result["exports"][0]["loss_differences"]["test"], -1e-4)

    def test_packed_export_config_mismatch_prevents_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            _, data, reference, evaluator, _ = self.packed_fixture(directory)
            name = next(iter(reference["searches"][0]["config"]))
            reference["searches"][0]["config"][name] = 3
            with self.assertRaisesRegex(ValueError, "config differs"):
                MODULE.verify_packed_exports(
                    self.model, evaluator, data, reference, reference_dir=Path(directory)
                )
            evaluator.evaluate.assert_not_called()

    def test_packed_export_missing_weight_prevents_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data, reference, evaluator, _ = self.packed_fixture(directory)
            payload = torch.load(path, weights_only=True)
            del payload["fixed_state"]["model.norm.weight"]
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "parameter/buffer names do not match"):
                MODULE.verify_packed_exports(
                    self.model, evaluator, data, reference, reference_dir=Path(directory)
                )
            evaluator.evaluate.assert_not_called()
            for parameter in self.model.parameters():
                self.assertTrue(torch.all(parameter == -42))

    def test_requested_packed_verification_requires_existing_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data, reference, evaluator, _ = self.packed_fixture(directory)
            path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "packed export is missing"):
                MODULE.verify_packed_exports(
                    self.model, evaluator, data, reference, reference_dir=Path(directory)
                )
            with self.assertRaisesRegex(ValueError, "records no exports"):
                MODULE.verify_packed_exports(
                    self.model, evaluator, data, {"searches": []}, reference_dir=Path(directory)
                )
            evaluator.evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
