import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from adaptive_quant.quantization import (
    QuantizedModel,
    apply_export,
    pack_bits,
    quantizable_linear_names,
    quantize_tensor,
    unpack_bits,
)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(11, 7)
        self.first = nn.Linear(7, 5)
        self.second = nn.Linear(5, 7, bias=False)
        self.lm_head = nn.Linear(7, 11, bias=False)
        self.register_buffer("offset", torch.tensor([0.25, 0.75]))

    def forward(self, tokens):
        return self.lm_head(self.second(torch.relu(self.first(self.embedding(tokens)))))


class PackedBitsTests(unittest.TestCase):
    def test_roundtrip_all_codes_and_partial_final_bytes(self):
        generator = torch.Generator().manual_seed(7)
        for bits in (3, 4, 5):
            for count in (0, 1, 2, 3, 7, 8, 9, 17, 127, 131):
                with self.subTest(bits=bits, count=count):
                    values = torch.randint(0, 1 << bits, (count,), generator=generator, dtype=torch.uint8)
                    packed = pack_bits(values, bits)
                    self.assertEqual(packed.numel(), (count * bits + 7) // 8)
                    self.assertTrue(torch.equal(unpack_bits(packed, bits, count), values))
            codes = torch.arange(1 << bits, dtype=torch.uint8)
            self.assertTrue(torch.equal(unpack_bits(pack_bits(codes, bits), bits, len(codes)), codes))

    def test_bit_layout_matches_independent_integer_encoding(self):
        for bits in (3, 4, 5):
            values = [0, 1, (1 << bits) - 1, 2, 5, 0, 7, 3, 1]
            encoded = sum(code << (index * bits) for index, code in enumerate(values))
            expected = encoded.to_bytes((len(values) * bits + 7) // 8, "little")
            self.assertEqual(bytes(pack_bits(torch.tensor(values), bits).tolist()), expected)

    def test_invalid_inputs(self):
        for bad in (torch.tensor([-1]), torch.tensor([8]), torch.tensor([1.5])):
            with self.assertRaises(ValueError):
                pack_bits(bad, 3)
        with self.assertRaises(ValueError):
            unpack_bits(torch.zeros(3, dtype=torch.uint8), 3, 1)
        with self.assertRaises(ValueError):
            pack_bits(torch.zeros(2, dtype=torch.uint8), 2)


class GroupedQuantizationTests(unittest.TestCase):
    def test_zero_and_constant_weights_are_finite_and_preserved(self):
        for bits in (3, 4, 5):
            for value in (0.0, 2.5, -2.5, 1e-8, -1e-8):
                with self.subTest(bits=bits, value=value):
                    weight = torch.full((3, 11), value)
                    quantized = quantize_tensor(weight, bits, group_size=4)
                    restored = quantized.dequantize()
                    self.assertTrue(torch.isfinite(restored).all())
                    torch.testing.assert_close(restored, weight, atol=1e-12, rtol=1e-6)
                    self.assertEqual(quantized.scales.dtype, torch.float32)
                    self.assertEqual(quantized.scales.shape, (3, 3))
                    self.assertEqual(quantized.nbytes, (33 * bits + 7) // 8 + 9 * 5)

    def test_groups_restart_on_each_row_and_ignore_padding(self):
        weight = torch.tensor([[1.0, 2, 3, 4, 5], [-10.0, -20, -30, -40, -50]])
        quantized = quantize_tensor(weight, 4, group_size=3)
        expected_scales = torch.tensor([[3 / 15, 5 / 15], [30 / 15, 50 / 15]])
        torch.testing.assert_close(quantized.scales, expected_scales)
        restored = quantized.dequantize()
        scales_per_weight = expected_scales.repeat_interleave(3, dim=-1)[:, :5]
        self.assertTrue(((restored - weight).abs() <= scales_per_weight / 2 + 1e-6).all())
        self.assertEqual(quantized.codes.numel(), 5)

    def test_noncontiguous_input_is_supported(self):
        weight = torch.arange(-15, 15, dtype=torch.float32).reshape(5, 6).T
        restored = quantize_tensor(weight, 5, group_size=4).dequantize()
        self.assertEqual(restored.shape, weight.shape)
        self.assertLess((restored - weight).abs().max().item(), 1)

    def test_nonfinite_or_empty_weight_rejected(self):
        for weight in (torch.tensor([float("nan")]), torch.tensor([float("inf")]), torch.empty(0)):
            with self.assertRaises(ValueError):
                quantize_tensor(weight, 4)


class QuantizedModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = ToyModel()
        self.wrapper = QuantizedModel(self.model, group_size=4)

    def test_lm_head_excluded_and_originals_are_independent_cpu_copies(self):
        self.assertEqual(quantizable_linear_names(self.model), ("first", "second"))
        self.assertEqual(self.wrapper.config, {"first": 16, "second": 16})
        original = self.wrapper.originals["first"]
        self.assertEqual(original.device.type, "cpu")
        self.assertNotEqual(original.data_ptr(), self.model.first.weight.data_ptr())
        unchanged = {name: value.clone() for name, value in self.wrapper.originals.items()}
        for bits in (4, 3, 5, 3, 4, 16):
            self.wrapper.set_config(dict.fromkeys(self.wrapper.names, bits))
            for name in self.wrapper.names:
                torch.testing.assert_close(self.wrapper.originals[name], unchanged[name], rtol=0, atol=0)

    def test_every_bit_change_uses_original_not_previous_quantization(self):
        original = self.wrapper.originals["first"].clone()
        for bits in (4, 3, 5):
            self.wrapper.set_config({"first": bits})
            expected = quantize_tensor(original, bits, 4).dequantize()
            torch.testing.assert_close(self.model.first.weight, expected, rtol=0, atol=0)
        self.wrapper.set_config({"first": 16})
        torch.testing.assert_close(self.model.first.weight, original, rtol=0, atol=0)

    def test_temporary_config_restores_after_exception_and_nested_context(self):
        self.wrapper.set_config({"first": 4, "second": 4})
        before = copy.deepcopy(self.model.state_dict())
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            with self.wrapper.temporary_config({"first": 3}):
                self.assertEqual(self.wrapper.config["first"], 3)
                with self.wrapper.temporary_config({"second": 5}):
                    self.assertEqual(self.wrapper.config["second"], 5)
                self.assertEqual(self.wrapper.config["second"], 4)
                raise RuntimeError("evaluation failed")
        self.assertEqual(self.wrapper.config, {"first": 4, "second": 4})
        for key, expected in before.items():
            torch.testing.assert_close(self.model.state_dict()[key], expected, rtol=0, atol=0)

    def test_temporary_config_restores_exact_live_weights_without_requantizing(self):
        self.model.half()
        self.wrapper.set_config({"first": 4, "second": 4})
        # A live weight may differ from RTN(original). Restoring from the
        # original tensor would lose this state, even without an exception.
        with torch.no_grad():
            self.model.first.weight.add_(0.125)
        before = self.model.first.weight.detach().clone()
        parameter = self.model.first.weight
        storage = parameter.data_ptr()
        config = self.wrapper.config
        with patch("adaptive_quant.quantization.quantize_tensor", wraps=quantize_tensor) as quantize:
            with self.wrapper.temporary_config({"first": 3, "second": 4}):
                self.assertFalse(torch.equal(parameter, before))
                snapshots = self.wrapper._temporary_snapshots[-1]
                self.assertEqual(set(snapshots), {"first"})
                self.assertEqual(snapshots["first"].device.type, "cpu")
                self.assertNotEqual(snapshots["first"].data_ptr(), storage)
            self.assertEqual(quantize.call_count, 1)
        self.assertIs(self.model.first.weight, parameter)
        self.assertEqual(parameter.data_ptr(), storage)
        self.assertEqual(parameter.dtype, torch.float16)
        self.assertEqual(parameter.device.type, "cpu")
        self.assertIs(self.wrapper.config, config)
        self.assertEqual(config, {"first": 4, "second": 4})
        torch.testing.assert_close(parameter, before, rtol=0, atol=0)
        self.assertEqual(self.wrapper._temporary_snapshots, [])

    def test_temporary_config_restores_after_partial_application_failure(self):
        self.wrapper.set_config({"first": 4, "second": 4})
        before = copy.deepcopy(self.model.state_dict())
        calls = 0

        def fail_second_quantization(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("second matrix failed")
            return quantize_tensor(*args, **kwargs)

        with patch("adaptive_quant.quantization.quantize_tensor", side_effect=fail_second_quantization):
            with self.assertRaisesRegex(RuntimeError, "second matrix failed"):
                with self.wrapper.temporary_config({"first": 3, "second": 5}):
                    self.fail("failed entry must not yield")
        self.assertEqual(calls, 2)
        self.assertEqual(self.wrapper.config, {"first": 4, "second": 4})
        self.assertEqual(self.wrapper._temporary_snapshots, [])
        for key, expected in before.items():
            torch.testing.assert_close(self.model.state_dict()[key], expected, rtol=0, atol=0)

    def test_nested_scopes_restore_same_matrix_and_additional_body_updates(self):
        self.wrapper.set_config({"first": 4, "second": 4})
        before = copy.deepcopy(self.model.state_dict())
        with self.wrapper.temporary_config({"first": 3}):
            outer_first = self.model.first.weight.detach().clone()
            with self.wrapper.temporary_config({"first": 5}):
                self.wrapper.set_config({"second": 3})
                self.assertEqual(self.wrapper.config, {"first": 5, "second": 3})
            self.assertEqual(self.wrapper.config, {"first": 3, "second": 4})
            torch.testing.assert_close(self.model.first.weight, outer_first, rtol=0, atol=0)
            self.wrapper.set_config({"second": 5})
        self.assertEqual(self.wrapper.config, {"first": 4, "second": 4})
        self.assertEqual(self.wrapper._temporary_snapshots, [])
        for key, expected in before.items():
            torch.testing.assert_close(self.model.state_dict()[key], expected, rtol=0, atol=0)

    def test_invalid_config_does_not_partially_mutate_model(self):
        before = self.model.first.weight.clone()
        with self.assertRaises(ValueError):
            self.wrapper.set_config({"first": 3, "second": 2})
        self.assertEqual(self.wrapper.config, {"first": 16, "second": 16})
        torch.testing.assert_close(self.model.first.weight, before)

    def test_size_includes_bias_embedding_head_buffer_and_partial_groups(self):
        fixed = (11 * 7 + 5 + 7 * 11 + 2) * 4
        first = (35 * 3 + 7) // 8 + (5 * 2) * 5
        second = (35 * 5 + 7) // 8 + (7 * 2) * 5
        self.assertEqual(self.wrapper.model_bytes({"first": 3, "second": 5}), fixed + first + second)
        all_dense = sum(value.numel() * value.element_size() for value in self.model.state_dict().values())
        self.assertEqual(self.wrapper.model_bytes(), all_dense)
        only_first = QuantizedModel(self.model, group_size=4, matrix_names=["first"])
        self.assertEqual(only_first.model_bytes({"first": 3}), all_dense - 35 * 4 + first)

    def test_tied_excluded_weights_counted_once(self):
        self.model.lm_head.weight = self.model.embedding.weight
        wrapper = QuantizedModel(self.model, group_size=4)
        expected = sum(p.numel() * p.element_size() for p in self.model.parameters()) + 8
        self.assertEqual(wrapper.model_bytes(), expected)

    def test_selected_tied_weights_rejected(self):
        model = nn.Module()
        model.a = nn.Linear(5, 5, bias=False)
        model.b = nn.Linear(5, 5, bias=False)
        model.b.weight = model.a.weight
        with self.assertRaisesRegex(ValueError, "tied"):
            QuantizedModel(model)

    def test_export_reconstructs_weights_and_logits(self):
        self.wrapper.set_config({"first": 3, "second": 5})
        tokens = torch.tensor([[1, 2, 3, 4]])
        expected_logits = self.model(tokens)
        with tempfile.TemporaryDirectory() as directory:
            path = self.wrapper.export(Path(directory) / "packed.pt")
            payload = torch.load(path, weights_only=True)
            self.assertEqual(payload["tensor_payload_bytes"], self.wrapper.model_bytes())
            self.assertEqual(payload["matrices"]["first"]["codes"].numel(), (35 * 3 + 7) // 8)
            self.assertNotIn("first.weight", payload["fixed_state"])
            loaded = ToyModel()
            config = apply_export(loaded, path)
            self.assertEqual(config, {"first": 3, "second": 5})
            torch.testing.assert_close(loaded(tokens), expected_logits, rtol=0, atol=0)

    def test_export_config_does_not_change_live_assignment(self):
        self.wrapper.set_config({"first": 4, "second": 4})
        before = self.model.first.weight.clone()
        with tempfile.TemporaryDirectory() as directory:
            path = self.wrapper.export(Path(directory) / "mixed.pt", {"first": 3, "second": 16})
            loaded = ToyModel()
            apply_export(loaded, path)
            torch.testing.assert_close(loaded.second.weight, self.wrapper.originals["second"], rtol=0, atol=0)
        self.assertEqual(self.wrapper.config, {"first": 4, "second": 4})
        torch.testing.assert_close(self.model.first.weight, before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
