"""Engineering tests for explicit, persistent W8 endpoint accounting."""

from contextlib import contextmanager
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from adaptive_quant.endpoint_quantization import (
    apply_int8_endpoints,
    quantize_int8_endpoint,
    unpack_int8_endpoint,
)
from adaptive_quant.gptq_bank import _fixed_manifest


class EndpointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(11, 8, dtype=torch.float16)
        self.body = nn.Linear(8, 8, bias=False, dtype=torch.float16)
        self.lm_head = nn.Linear(8, 11, bias=False, dtype=torch.float16)


class FixtureBank:
    def __init__(self, model):
        self.model = model
        self.names = ("body",)
        self.bits = (3, 4, 5)
        self.group_size = 128
        self.device = torch.device("cpu")
        self.config = {"body": 4}
        self._variants = {bit: torch.full_like(model.body.weight, bit / 10) for bit in self.bits}
        model.body.weight.data = self._variants[4]
        fixed = _fixed_manifest(model, self.names)
        self.metadata = {
            "format": "engineering-fixture",
            "fixed_manifest": fixed,
            "fixed_weight_bytes": sum(value["bytes"] for value in fixed.values()),
            "calibration_hash": "fixture",
            "names": list(self.names),
        }

    def model_bytes(self, updates=None):
        bit = self.config["body"] if not updates else updates.get("body", self.config["body"])
        return self.metadata["fixed_weight_bytes"] + 64 * bit // 8 + 8 * 5

    def set_config(self, updates):
        self.config.update(updates)
        self.model.body.weight.data = self._variants[self.config["body"]]

    @contextmanager
    def temporary_config(self, updates):
        previous = self.config.copy()
        try:
            self.set_config(updates)
            yield self
        finally:
            self.set_config(previous)


class EndpointQuantizationTests(unittest.TestCase):
    def test_partial_groups_zero_rows_and_exact_saved_roundtrip(self):
        weight = torch.linspace(-1, 1, 27).reshape(3, 9).half()
        weight[1].zero_()
        payload, restored, entry = quantize_int8_endpoint(weight, group_size=4)
        self.assertTrue(torch.equal(restored, unpack_int8_endpoint(payload)))
        self.assertEqual(payload["codes"].numel(), 27)
        self.assertEqual(entry["payload_bytes"], 27 + 9 * 5)
        self.assertEqual(entry["original_bytes"], 54)
        self.assertTrue(torch.equal(restored[1], weight[1]))
        self.assertTrue(entry["exact_fp16_roundtrip"])
        self.assertGreater(entry["weight_relative_l2_error"], 0)
        self.assertLess(entry["weight_relative_l2_error"], 0.02)

    def test_nonfinite_and_non_fp16_inputs_rejected(self):
        with self.assertRaises(ValueError):
            quantize_int8_endpoint(torch.ones(2, 8))
        value = torch.ones(2, 8).half()
        value[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            quantize_int8_endpoint(value)

    def test_overlay_accounting_metadata_and_body_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = FixtureBank(EndpointModel())
            source_meta = copy.deepcopy(bank.metadata)
            original_bytes = bank.model_bytes()
            original_body_pointer = bank.model.body.weight.data_ptr()
            wrapper = apply_int8_endpoints(bank, directory)
            overlay = wrapper.metadata["endpoint_quantization"]
            self.assertEqual(bank.metadata, source_meta)
            self.assertEqual(overlay["original_endpoint_bytes"], 2 * 11 * 8 * 2)
            self.assertEqual(overlay["packed_endpoint_bytes"], 2 * (11 * 8 + 11 * 5))
            self.assertEqual(wrapper.model_bytes(), original_bytes - overlay["saved_bytes"])
            self.assertEqual(original_body_pointer, bank.model.body.weight.data_ptr())
            endpoint_pointer = bank.model.lm_head.weight.data_ptr()
            with wrapper.temporary_config({"body": 5}):
                self.assertEqual(wrapper.config, {"body": 5})
                self.assertEqual(wrapper.model_bytes(), bank.model_bytes() - overlay["saved_bytes"])
            self.assertEqual(wrapper.config, {"body": 4})
            self.assertEqual(endpoint_pointer, bank.model.lm_head.weight.data_ptr())
            self.assertNotEqual(
                json.dumps(wrapper.metadata, sort_keys=True), json.dumps(bank.metadata, sort_keys=True)
            )

    def test_reload_reuses_identical_manifest_and_metadata(self):
        original = EndpointModel()
        with tempfile.TemporaryDirectory() as directory:
            first = apply_int8_endpoints(FixtureBank(copy.deepcopy(original)), directory)
            manifest_bytes = (Path(directory) / "manifest.json").read_bytes()
            second = apply_int8_endpoints(FixtureBank(copy.deepcopy(original)), directory)
            self.assertEqual(manifest_bytes, (Path(directory) / "manifest.json").read_bytes())
            self.assertEqual(first.metadata, second.metadata)
            self.assertEqual(first.model_bytes(), second.model_bytes())
            self.assertTrue(torch.equal(first.model.lm_head.weight, second.model.lm_head.weight))
            self.assertTrue(
                torch.equal(first.model.model.embed_tokens.weight, second.model.model.embed_tokens.weight)
            )
            with self.assertRaisesRegex(ValueError, "already"):
                apply_int8_endpoints(second, directory)

    def test_source_mismatch_fails_before_weight_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = FixtureBank(EndpointModel())
            bank.model.lm_head.weight.data.add_(1)
            original_pointer = bank.model.model.embed_tokens.weight.data_ptr()
            with self.assertRaisesRegex(ValueError, "original verified"):
                apply_int8_endpoints(bank, directory)
            self.assertEqual(original_pointer, bank.model.model.embed_tokens.weight.data_ptr())

    def test_cached_payload_corruption_is_detected(self):
        original = EndpointModel()
        with tempfile.TemporaryDirectory() as directory:
            apply_int8_endpoints(FixtureBank(copy.deepcopy(original)), directory)
            with (Path(directory) / "endpoint_1_w8.pt").open("ab") as stream:
                stream.write(b"corrupt")
            bank = FixtureBank(copy.deepcopy(original))
            original_pointer = bank.model.model.embed_tokens.weight.data_ptr()
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                apply_int8_endpoints(bank, directory)
            self.assertEqual(original_pointer, bank.model.model.embed_tokens.weight.data_ptr())


if __name__ == "__main__":
    unittest.main()
