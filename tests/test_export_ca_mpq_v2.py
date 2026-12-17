"""CPU engineering checks for a standalone selected-weight export."""

import copy
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from safetensors.torch import save_file

from adaptive_quant.endpoint_quantization import ENDPOINTS, quantize_int8_endpoint
from adaptive_quant.gptq_bank import _fixed_manifest, pack_candidate
from scripts.export_ca_mpq_v2 import _write_bundle, load_export, read_fixed_norms, sha


class FixtureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(11, 8, dtype=torch.float16)
        self.model.norm = nn.LayerNorm(8, dtype=torch.float16)
        self.body = nn.Linear(8, 8, bias=False, dtype=torch.float16)
        self.lm_head = nn.Linear(8, 11, bias=False, dtype=torch.float16)


def make_bundle(directory, architecture=None):
    model = FixtureModel()
    bank_dir, endpoint_dir = directory / "bank", directory / "endpoints"
    bank_dir.mkdir()
    endpoint_dir.mkdir()
    fixed = _fixed_manifest(model, ("body",))
    weight = torch.arange(64).reshape(8, 8).remainder(16).half()
    scales, zeros = torch.ones(8, 2), torch.zeros(8, 2)
    payload, entry = pack_candidate(weight, scales, zeros, 4, 4)
    path = bank_dir / "body.pt"
    torch.save(payload, path)
    entry.update(file=path.name, file_sha256=sha(path), serialized_bytes=path.stat().st_size)
    model.body.weight.data = weight
    endpoints = {"endpoints": {}}
    parameters = dict(model.named_parameters())
    for index, name in enumerate(ENDPOINTS):
        payload, restored, detail = quantize_int8_endpoint(parameters[name], 4)
        path = endpoint_dir / f"endpoint{index}.pt"
        torch.save(payload, path)
        detail.update(file=path.name, file_sha256=sha(path), serialized_bytes=path.stat().st_size)
        endpoints["endpoints"][name] = detail
        parameters[name].data = restored
    bank = {"names": ["body"], "group_size": 4, "fixed_manifest": fixed, "matrices": {"body": {"4": entry}}}
    fixed_values = {name: parameters[name].detach().clone() for name in fixed if name not in ENDPOINTS}
    size = (
        entry["payload_bytes"]
        + sum(item["payload_bytes"] for item in endpoints["endpoints"].values())
        + sum(value.numel() * value.element_size() for value in fixed_values.values())
    )
    selection = {"config": {"body": 4}, "payload_bytes": size, "budget_bytes": size}
    output = directory / "export"
    provenance = {"fixture": True}
    if architecture is not None:
        provenance["architecture"] = architecture
    manifest = _write_bundle(
        output, bank_dir, bank, selection, endpoint_dir, endpoints, fixed_values, provenance
    )
    return model, output, manifest


class ExportTests(unittest.TestCase):
    def test_self_contained_model_restoration_after_bank_removal(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected, output, meta = make_bundle(directory)
            shutil.rmtree(directory / "bank")
            shutil.rmtree(directory / "endpoints")
            actual = load_export(FixtureModel(), output, device="cpu")
            for name, value in expected.state_dict().items():
                self.assertTrue(torch.equal(actual.state_dict()[name], value), name)
            self.assertEqual(actual.ca_mpq_export_metadata, meta)
            self.assertTrue(meta["all_exported_tensors_cpu_reconstructed_and_hash_verified"])
            self.assertEqual(meta["payload_bytes"], meta["budget_bytes"])

    def test_corrupt_file_rejected_before_model_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, output, meta = make_bundle(Path(temporary))
            with (output / meta["endpoints"][ENDPOINTS[1]]["file"]).open("ab") as stream:
                stream.write(b"corrupt")
            model = FixtureModel()
            original = copy.deepcopy(model.state_dict())
            with self.assertRaisesRegex(ValueError, "integrity"):
                load_export(model, output, device="cpu")
            self.assertTrue(
                all(torch.equal(value, model.state_dict()[name]) for name, value in original.items())
            )

    def test_wrong_assignment_and_size_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, output, meta = make_bundle(Path(temporary))
            changed = copy.deepcopy(meta)
            changed["config"]["body"] = 3
            (output / "manifest.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "bit assignment"):
                load_export(FixtureModel(), output, device="cpu")
            changed = copy.deepcopy(meta)
            changed["payload_bytes"] += 1
            (output / "manifest.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "accounting"):
                load_export(FixtureModel(), output, device="cpu")

    def test_norms_are_read_selectively_from_original_safetensors(self):
        model = FixtureModel()
        records = {
            name: entry for name, entry in _fixed_manifest(model, ("body",)).items() if name not in ENDPOINTS
        }
        values = {name: dict(model.named_parameters())[name].detach().clone() for name in records}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save_file(values, directory / "source.safetensors")
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {name: "source.safetensors" for name in records}})
            )
            loaded = read_fixed_norms(directory, records)
            self.assertTrue(all(torch.equal(value, loaded[name]) for name, value in values.items()))

    def test_attention_architecture_and_config_hash_are_verified(self):
        architecture = {
            "model_type": "engineering_fixture",
            "hidden_size": 8,
            "num_attention_heads": 2,
            "rope_theta": 10000.0,
        }
        with tempfile.TemporaryDirectory() as temporary:
            _, output, _ = make_bundle(Path(temporary), architecture)
            model = FixtureModel()
            model.config = SimpleNamespace(**architecture)
            load_export(model, output, device="cpu")
            model.config.num_attention_heads = 4
            with self.assertRaisesRegex(ValueError, "num_attention_heads"):
                load_export(model, output, device="cpu")
            (output / "config.json").write_text(json.dumps({**architecture, "rope_theta": 1234.0}))
            with self.assertRaisesRegex(ValueError, "config integrity"):
                load_export(model, output, device="cpu")

    def test_hf_architecture_without_original_weights_preserves_forward(self):
        # A small random engineering fixture, never an experimental benchmark.
        from transformers import LlamaConfig, LlamaForCausalLM
        from transformers.modeling_utils import no_init_weights
        from adaptive_quant.quantization import quantizable_linear_names

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
        config._attn_implementation = "sdpa"
        original = LlamaForCausalLM(config).half().eval()
        names = quantizable_linear_names(original)
        fixed = _fixed_manifest(original, names)
        parameters = dict(original.named_parameters())
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            bank_dir, endpoint_dir = directory / "bank", directory / "endpoints"
            bank_dir.mkdir()
            endpoint_dir.mkdir()
            bank = {"names": names, "group_size": 16, "fixed_manifest": fixed, "matrices": {}}
            for index, name in enumerate(names):
                parameter = parameters[name + ".weight"]
                rows, columns = parameter.shape
                scales, zeros = (
                    torch.full((rows, columns // 16), 0.01),
                    torch.full((rows, columns // 16), 8.0),
                )
                codes = torch.round(parameter.float() / 0.01 + 8).clamp(0, 15)
                weight = ((codes - 8) * 0.01).half()
                payload, entry = pack_candidate(weight, scales, zeros, 4, 16)
                path = bank_dir / f"matrix_{index}.pt"
                torch.save(payload, path)
                entry.update(file=path.name, file_sha256=sha(path), serialized_bytes=path.stat().st_size)
                bank["matrices"][name] = {"4": entry}
                parameter.data = weight
            endpoints = {"endpoints": {}}
            for index, name in enumerate(ENDPOINTS):
                payload, restored, entry = quantize_int8_endpoint(parameters[name], 16)
                path = endpoint_dir / f"endpoint{index}.pt"
                torch.save(payload, path)
                entry.update(file=path.name, file_sha256=sha(path), serialized_bytes=path.stat().st_size)
                endpoints["endpoints"][name] = entry
                parameters[name].data = restored
            norms = {name: parameters[name].detach().clone() for name in fixed if name not in ENDPOINTS}
            size = (
                sum(bank["matrices"][name]["4"]["payload_bytes"] for name in names)
                + sum(entry["payload_bytes"] for entry in endpoints["endpoints"].values())
                + sum(value.numel() * value.element_size() for value in norms.values())
            )
            selected = {"config": dict.fromkeys(names, 4), "payload_bytes": size, "budget_bytes": size}
            output = directory / "export"
            _write_bundle(
                output,
                bank_dir,
                bank,
                selected,
                endpoint_dir,
                endpoints,
                norms,
                {"architecture": config.to_dict(), "model": {"attention_implementation": "sdpa"}},
            )
            with no_init_weights():
                restored = LlamaForCausalLM(copy.deepcopy(config)).half()
            load_export(restored, output, device="cpu")
            tokens = torch.arange(8).reshape(1, -1)
            with torch.inference_mode():
                self.assertTrue(torch.equal(original(tokens).logits, restored(tokens).logits))


if __name__ == "__main__":
    unittest.main()
