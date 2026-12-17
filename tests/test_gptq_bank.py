"""Packed-bank tests; miniature tensors are engineering fixtures, not experiments."""

from unittest.mock import Mock
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from adaptive_quant.gptq_bank import (
    FORMAT,
    _file_hash,
    _fixed_manifest,
    _pack_codes,
    _unpack_codes,
    calibration_hooks,
    load_bank,
    pack_candidate,
    unpack_candidate,
)
from adaptive_quant.quantization import pack_bits, unpack_bits


class CalibrationHookTests(unittest.TestCase):
    def test_hooks_detach_route_and_clean_up_on_failure(self):
        modules = {"q": nn.Identity(), "k": nn.Identity()}
        collectors = {key: Mock() for key in modules}
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with calibration_hooks(modules, collectors):
                modules["q"](torch.tensor([1.0], requires_grad=True))
                modules["k"](torch.tensor([2.0], requires_grad=True))
                raise ValueError("interrupted")

        for key, expected in (("q", 1.0), ("k", 2.0)):
            modules[key](torch.tensor([3.0]))
            collect = collectors[key].add_batch
            collect.assert_called_once()
            for tensor in collect.call_args.args:
                self.assertFalse(tensor.requires_grad)
                self.assertEqual(tensor.item(), expected)


class TwoProjectionFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(9, 3, bias=False, dtype=torch.float16)
        self.second = nn.Linear(9, 3, bias=False, dtype=torch.float16)
        self.lm_head = nn.Linear(3, 5, bias=False, dtype=torch.float16)


def fixture_candidate(bits, offset=0):
    codes = ((torch.arange(27).reshape(3, 9) + offset) % (1 << bits)).to(torch.uint8)
    scales = torch.tensor([[0.02, 0.03, 0.04], [0.05, 0.06, 0.07], [0.08, 0.09, 0.1]])
    zeros = torch.full((3, 3), (1 << bits) // 2, dtype=torch.float32)
    groups = torch.arange(9) // 4
    weight = ((codes.float() - zeros[:, groups]) * scales[:, groups]).half()
    return weight, scales, zeros


def write_fixture(directory, model):
    names = ("first", "second")
    fixed = _fixed_manifest(model, names)
    matrices = {}
    for index, name in enumerate(names):
        matrices[name] = {}
        for bits in (3, 4, 5):
            weight, scales, zeros = fixture_candidate(bits, index)
            payload, entry = pack_candidate(weight, scales, zeros, bits, 4)
            path = directory / f"{name}_{bits}.pt"
            torch.save(payload, path)
            entry.update(file=path.name, file_sha256=_file_hash(path), serialized_bytes=path.stat().st_size)
            matrices[name][str(bits)] = entry
    meta = {
        "format": FORMAT,
        "status": "completed",
        "names": list(names),
        "bit_options": [3, 4, 5],
        "baseline_bits": 4,
        "group_size": 4,
        "fixed_manifest": fixed,
        "fixed_weight_bytes": sum(value["bytes"] for value in fixed.values()),
        "matrices": matrices,
    }
    meta["total_payload_by_uniform_bits"] = {
        str(bit): meta["fixed_weight_bytes"]
        + sum(value[str(bit)]["payload_bytes"] for value in matrices.values())
        for bit in (3, 4, 5)
    }
    (directory / "manifest.json").write_text(json.dumps(meta))
    return meta


class PackingTests(unittest.TestCase):
    def test_packed_codes_match_existing_independent_format(self):
        for bits in (3, 4, 5):
            for count in (1, 7, 8, 9, 27, 128):
                with self.subTest(bits=bits, count=count):
                    codes = (torch.arange(count) % (1 << bits)).to(torch.uint8)
                    packed = _pack_codes(codes, bits)
                    self.assertTrue(torch.equal(packed, pack_bits(codes, bits)))
                    self.assertTrue(torch.equal(_unpack_codes(packed, bits, count, "cpu"), codes))
                    self.assertTrue(torch.equal(unpack_bits(packed, bits, count), codes))

    def test_all_bit_widths_exact_fp16_roundtrip_and_measured_size(self):
        for bits in (3, 4, 5):
            with self.subTest(bits=bits):
                weight, scales, zeros = fixture_candidate(bits)
                payload, entry = pack_candidate(weight, scales, zeros, bits, 4)
                restored = unpack_candidate(payload)
                self.assertTrue(torch.equal(restored, weight))
                self.assertEqual(entry["payload_bytes"], (27 * bits + 7) // 8 + 9 * 5)
                self.assertTrue(entry["exact_fp16_roundtrip"])

    def test_wrong_grid_and_corrupt_metadata_are_rejected(self):
        weight, scales, zeros = fixture_candidate(4)
        with self.assertRaises(ValueError):
            pack_candidate(weight + 0.001, scales, zeros, 4, 4)
        with self.assertRaises(ValueError):
            pack_candidate(weight, scales, zeros + 0.5, 4, 4)
        payload, _ = pack_candidate(weight, scales, zeros, 4, 4)
        payload["codes"] = payload["codes"][:-1]
        with self.assertRaises(ValueError):
            unpack_candidate(payload)


class BankTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.model = TwoProjectionFixture()
        self.metadata = write_fixture(self.directory, self.model)

    def tearDown(self):
        self.temporary.cleanup()

    def test_switching_shares_candidate_storage_and_preserves_parameter_identity(self):
        bank = load_bank(self.model, self.directory, device="cpu")
        parameter = self.model.first.weight
        initial = parameter.data_ptr()
        self.assertEqual(bank.loaded_candidate_count, 6)
        self.assertEqual(bank.resident_candidate_bytes, 6 * 27 * 2)
        bank.set_config({"first": 3})
        self.assertIs(parameter, self.model.first.weight)
        self.assertEqual(parameter.data_ptr(), bank._variants["first"][3].data_ptr())
        self.assertNotEqual(initial, parameter.data_ptr())
        self.assertTrue(torch.equal(parameter, fixture_candidate(3)[0]))
        expected = (
            bank.metadata["fixed_weight_bytes"]
            + bank.metadata["matrices"]["first"]["3"]["payload_bytes"]
            + bank.metadata["matrices"]["second"]["4"]["payload_bytes"]
        )
        self.assertEqual(bank.model_bytes(), expected)
        self.assertEqual(
            bank.model_bytes({"first": 5, "second": 5}), self.metadata["total_payload_by_uniform_bits"]["5"]
        )
        self.assertEqual(bank.config, {"first": 3, "second": 4})

    def test_nested_transactions_restore_changes_even_after_exception(self):
        bank = load_bank(self.model, self.directory, device="cpu")
        pointers = {name: bank._modules[name].weight.data_ptr() for name in bank.names}
        with self.assertRaises(RuntimeError):
            with bank.temporary_config({"first": 3}):
                with bank.temporary_config({"second": 5}):
                    self.assertEqual(bank.config, {"first": 3, "second": 5})
                self.assertEqual(bank.config, {"first": 3, "second": 4})
                bank.set_config({"second": 3})
                raise RuntimeError("Intentional fixture failure")
        self.assertEqual(bank.config, {"first": 4, "second": 4})
        self.assertEqual(pointers, {name: bank._modules[name].weight.data_ptr() for name in bank.names})

    def test_invalid_assignment_is_atomic(self):
        bank = load_bank(self.model, self.directory, device="cpu")
        before = self.model.first.weight.data_ptr()
        for update in ({"first": 3, "second": 8}, {"unknown": 3}, {"first": True}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                bank.set_config(update)
            self.assertEqual(bank.config, {"first": 4, "second": 4})
            self.assertEqual(before, self.model.first.weight.data_ptr())

    def test_fixed_tensor_change_fails_loading(self):
        self.model.lm_head.weight.data.add_(1)
        with self.assertRaisesRegex(ValueError, "fixed tensors"):
            load_bank(self.model, self.directory, device="cpu")

    def test_file_corruption_is_detected_before_unpickling(self):
        with (self.directory / "first_3.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "file hash"):
            load_bank(self.model, self.directory, device="cpu")

    def test_payload_manifest_mismatch_fails_loading(self):
        self.metadata["matrices"]["first"]["3"]["payload_bytes"] += 1
        (self.directory / "manifest.json").write_text(json.dumps(self.metadata))
        with self.assertRaisesRegex(ValueError, "byte count"):
            load_bank(self.model, self.directory, device="cpu")


if __name__ == "__main__":
    unittest.main()
