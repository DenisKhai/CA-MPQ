"""Offline regression tests for provenance, leakage prevention and model causality."""

import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from adaptive_quant.data import _pg19_documents, _wikitext_articles, prepare_data, token_blocks
from adaptive_quant.models import TinyCausalLM, TinyTokenizer, load_model


class IntegerTokenizer:
    vocab_size = 1000
    eos_token_id = None
    name_or_path = "integer-test-tokenizer"

    def encode(self, text, add_special_tokens=False):
        return [int(value) for value in text.split()]

    def decode(self, tokens, **kwargs):
        return " ".join(map(str, tokens))


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_blocks_preserve_boundary_context_and_score_each_target_once(self):
        blocks = token_blocks(range(12), seq_len=4)
        self.assertEqual(blocks.tolist(), [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]])
        self.assertEqual(blocks[:, 1:].flatten().tolist(), list(range(1, 9)))
        self.assertEqual(token_blocks(range(4), seq_len=4).shape, (0, 5))
        self.assertEqual(token_blocks(range(12), seq_len=4, max_samples=1).shape, (1, 5))

    def test_local_splits_are_separate_and_manifest_matches_saved_tensors(self):
        for split, start in [("train", 10), ("validation", 100), ("test", 200)]:
            (self.root / f"{split}.txt").write_text(" ".join(map(str, range(start, start + 30))))
        config = {"dataset": {"name": "local", "path": str(self.root), "samples": 2, "seq_len": 4}}
        data = prepare_data(config, IntegerTokenizer(), self.root / "out")
        self.assertEqual(data["calibration"][0].tolist(), [10, 11, 12, 13, 14])
        self.assertEqual(data["validation"][0, 0].item(), 100)
        self.assertEqual(data["test"][0, 0].item(), 200)
        manifest = json.loads((self.root / "out/data_manifest.json").read_text())
        for split in ("calibration", "validation", "test"):
            self.assertTrue(
                torch.equal(torch.load(self.root / f"out/{split}.pt", weights_only=True), data[split])
            )
            self.assertEqual(manifest["splits"][split]["evaluated_tokens"], 8)
            self.assertEqual(manifest["splits"][split]["shape"], [2, 5])
            self.assertEqual(len(manifest["splits"][split]["tensor_sha256"]), 64)
        self.assertFalse(manifest["padding"])

    def test_local_duplicate_documents_rejected_before_outputs_written(self):
        for split in ("train", "validation", "test"):
            (self.root / f"{split}.txt").write_text("1 2 3 4 5 6 7 8 9\n")
        config = {"name": "local", "path": str(self.root), "samples": 1, "seq_len": 4}
        with self.assertRaisesRegex(ValueError, "Document overlap"):
            prepare_data(config, IntegerTokenizer(), self.root / "out")
        self.assertFalse((self.root / "out/calibration.pt").exists())

    def test_local_does_not_make_heldout_data_from_training_text(self):
        (self.root / "train.txt").write_text("1 2 3 4 5 6 7 8 9")
        config = {"name": "local", "path": str(self.root), "samples": 1, "seq_len": 4}
        with self.assertRaisesRegex(FileNotFoundError, "validation"):
            prepare_data(config, IntegerTokenizer(), self.root / "out")

    def test_documents_are_not_concatenated_to_hide_short_context(self):
        for split in ("train", "validation", "test"):
            (self.root / f"{split}.txt").write_text("1 2 3\f4 5 6")
        config = {"name": "local", "path": str(self.root), "samples": 1, "seq_len": 4}
        with self.assertRaisesRegex(ValueError, "found 0"):
            prepare_data(config, IntegerTokenizer(), self.root / "out")

    def test_synthetic_is_deterministic_disjoint_and_does_not_change_rng(self):
        config = {
            "seed": 7,
            "dataset": {
                "name": "synthetic",
                "seq_len": 12,
                "samples": {"calibration": 5, "validation": 3, "test": 4},
            },
        }
        rng = torch.get_rng_state().clone()
        first = prepare_data(config, TinyTokenizer(32), self.root / "first")
        second = prepare_data(config, TinyTokenizer(32), self.root / "second")
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        seen = set()
        for split in ("calibration", "validation", "test"):
            self.assertTrue(torch.equal(first[split], second[split]))
            hashes = {doc["sha256"] for doc in first["manifest"]["splits"][split]["documents"]}
            self.assertFalse(seen.intersection(hashes))
            seen.update(hashes)
        self.assertTrue(first["manifest"]["source"]["synthetic"])

    def test_invalid_sample_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            prepare_data({"name": "synthetic", "samples": 0}, TinyTokenizer(), self.root)

    def test_skip_blocks_selects_another_calibration_window_and_saves_matching_text(self):
        for split, start in [("train", 10), ("validation", 100), ("test", 200)]:
            (self.root / f"{split}.txt").write_text(" ".join(map(str, range(start, start + 40))))
        config = {
            "name": "local",
            "path": str(self.root),
            "samples": 2,
            "seq_len": 4,
            "skip_blocks": {"calibration": 2},
        }
        result = prepare_data(config, IntegerTokenizer(), self.root / "out")
        self.assertEqual(result["calibration"][0].tolist(), [18, 19, 20, 21, 22])
        self.assertEqual(result["validation"][0, 0].item(), 100)
        self.assertEqual(
            (self.root / "out/calibration.txt").read_text().strip(), "18 19 20 21 22 23 24 25 26"
        )
        self.assertEqual(result["manifest"]["splits"]["calibration"]["skip_blocks"], 2)

    def test_skip_blocks_can_cross_document_boundaries_without_padding(self):
        for split, start in [("train", 10), ("validation", 100), ("test", 200)]:
            document_a = " ".join(map(str, range(start, start + 9)))
            document_b = " ".join(map(str, range(start + 20, start + 29)))
            (self.root / f"{split}.txt").write_text(document_a + "\f" + document_b)
        result = prepare_data(
            {"name": "local", "path": str(self.root), "samples": 1, "seq_len": 4, "skip_blocks": 3},
            IntegerTokenizer(),
            self.root / "out",
        )
        self.assertEqual(result["calibration"][0].tolist(), [34, 35, 36, 37, 38])

    def test_synthetic_skip_selects_stable_subsequence(self):
        long_config = {"name": "synthetic", "samples": 5, "seq_len": 16}
        short_config = {"name": "synthetic", "samples": 2, "seq_len": 16, "skip_blocks": 2}
        full = prepare_data(long_config, TinyTokenizer(), self.root / "full")
        shifted = prepare_data(short_config, TinyTokenizer(), self.root / "shifted")
        for split in ("calibration", "validation", "test"):
            self.assertTrue(torch.equal(full[split][2:4], shifted[split]))

    def test_prepared_data_load_is_offline_and_can_select_trial_windows(self):
        tokenizer = TinyTokenizer()
        source = prepare_data(
            {"name": "synthetic", "seq_len": 16, "samples": 6}, tokenizer, self.root / "source"
        )
        config = {
            "name": "synthetic",
            "prepared_dir": str(self.root / "source"),
            "seq_len": 16,
            "samples": {"calibration": 2, "validation": 3, "test": 4},
            "skip_blocks": {"calibration": 3},
        }
        with patch("adaptive_quant.data._read_url", side_effect=AssertionError("Unexpected network request")):
            loaded = prepare_data(config, tokenizer, self.root / "loaded")
        self.assertTrue(torch.equal(source["calibration"][3:5], loaded["calibration"]))
        self.assertTrue(torch.equal(source["validation"][:3], loaded["validation"]))
        self.assertTrue(torch.equal(source["test"][:4], loaded["test"]))
        self.assertIn("manifest_sha256", loaded["manifest"]["prepared_from"])
        self.assertEqual(len(loaded["manifest"]["splits"]["calibration"]["documents"]), 2)
        # A derived subset is itself a complete, verifiable prepared artifact.
        reloaded = prepare_data(
            {"prepared_dir": str(self.root / "loaded")}, tokenizer, self.root / "reloaded"
        )
        self.assertTrue(torch.equal(reloaded["test"], loaded["test"]))

    def test_prepared_data_rejects_corrupted_tensor_even_outside_selected_window(self):
        tokenizer = TinyTokenizer()
        data = prepare_data(
            {"name": "synthetic", "seq_len": 16, "samples": 3}, tokenizer, self.root / "source"
        )
        data["test"][2, 0] = 3 + (int(data["test"][2, 0]) - 2) % 61
        torch.save(data["test"], self.root / "source/test.pt")
        with self.assertRaisesRegex(ValueError, "tensor SHA256 mismatch"):
            prepare_data(
                {"prepared_dir": str(self.root / "source"), "samples": 1}, tokenizer, self.root / "out"
            )
        self.assertFalse((self.root / "out/data_manifest.json").exists())

    def test_prepared_data_rejects_wrong_tokenizer_and_sequence_length(self):
        prepare_data(
            {"name": "synthetic", "seq_len": 16, "samples": 2}, TinyTokenizer(), self.root / "source"
        )
        with self.assertRaisesRegex(ValueError, "seq_len"):
            prepare_data(
                {"prepared_dir": str(self.root / "source"), "seq_len": 8}, TinyTokenizer(), self.root / "out"
            )
        with self.assertRaisesRegex(ValueError, "tokenizer fingerprint"):
            prepare_data({"prepared_dir": str(self.root / "source")}, TinyTokenizer(32), self.root / "out")

    def test_prepared_data_rejects_cross_split_document_overlap(self):
        data = prepare_data(
            {"name": "synthetic", "seq_len": 16, "samples": 2}, TinyTokenizer(), self.root / "source"
        )
        manifest = data["manifest"]
        manifest["splits"]["test"]["documents"][0]["sha256"] = manifest["splits"]["calibration"]["documents"][
            0
        ]["sha256"]
        (self.root / "source/data_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "document overlap"):
            prepare_data({"prepared_dir": str(self.root / "source")}, TinyTokenizer(), self.root / "out")

    def test_prepared_data_rejects_tampered_text(self):
        prepare_data(
            {"name": "synthetic", "seq_len": 16, "samples": 2}, TinyTokenizer(), self.root / "source"
        )
        (self.root / "source/validation.txt").write_text("modified")
        with self.assertRaisesRegex(ValueError, "text SHA256 mismatch"):
            prepare_data({"prepared_dir": str(self.root / "source")}, TinyTokenizer(), self.root / "out")

    def test_wikitext_rows_are_reassembled_as_articles_not_sections(self):
        rows = [
            {"text": value}
            for value in [
                "\n",
                " = First article = \n",
                "Paragraph one.\n",
                " = = A subsection = = \n",
                "More text.\n",
                " = Second article = \n",
                "Different text.\n",
            ]
        ]
        articles = list(_wikitext_articles(rows))
        self.assertEqual(len(articles), 2)
        self.assertIn("A subsection", articles[0]["text"])
        self.assertIn("More text", articles[0]["text"])
        self.assertNotIn("Second article", articles[0]["text"])

    def test_wikitext_uses_one_pinned_revision_and_official_splits(self):
        calls = []

        def fake_load(repo, subset, **kwargs):
            calls.append((repo, subset, kwargs))
            split = kwargs["split"]
            return [{"text": f" = {split} article = \n"}, {"text": (split + " content ") * 20}]

        fake_api = SimpleNamespace(dataset_info=lambda *args, **kwargs: SimpleNamespace(sha="a" * 40))
        modules = {
            "datasets": SimpleNamespace(load_dataset=fake_load),
            "huggingface_hub": SimpleNamespace(HfApi=lambda: fake_api),
        }
        with patch.dict("sys.modules", modules):
            data = prepare_data({"name": "wikitext2", "seq_len": 8, "samples": 1}, TinyTokenizer(), self.root)
        self.assertEqual([call[2]["split"] for call in calls], ["train", "validation", "test"])
        self.assertTrue(all(call[2]["revision"] == "a" * 40 for call in calls))
        self.assertTrue(all(call[2]["streaming"] for call in calls))
        self.assertEqual(data["manifest"]["source"]["resolved_revision"], "a" * 40)

    def test_pg19_downloads_only_required_books_and_checks_hashes(self):
        calls = []

        def download(url, timeout=60):
            calls.append(url)
            if "alt=media" in url:
                split = next(split for split in ("train", "validation", "test") if f"{split}%2F" in url)
                return ((split + " novel ") * 50).encode()
            split = next(split for split in ("train", "validation", "test") if f"prefix={split}%2F" in url)
            raw = ((split + " novel ") * 50).encode()
            listing = {
                "items": [
                    {
                        "name": f"{split}/{index}.txt",
                        "generation": "123456",
                        "size": str(len(raw)),
                        "md5Hash": base64.b64encode(hashlib.md5(raw).digest()).decode(),
                    }
                    for index in (100, 101, 102)
                ]
            }
            return json.dumps(listing).encode()

        config = {"name": "pg19", "seq_len": 8, "samples": 1, "cache_dir": str(self.root / "cache")}
        with patch("adaptive_quant.data._read_url", side_effect=download):
            result = prepare_data(config, TinyTokenizer(), self.root / "out")
        self.assertEqual(len(calls), 6)  # 3 listings + 1 book per official split
        for split in ("calibration", "validation", "test"):
            document = result["manifest"]["splits"][split]["documents"][0]
            self.assertEqual(document["source_revision"], "123456")
            self.assertIn("generation=123456", document["url"])
            self.assertEqual(len(document["raw_sha256"]), 64)
        with patch("adaptive_quant.data._read_url", side_effect=AssertionError("Unexpected network request")):
            again = prepare_data(config, TinyTokenizer(), self.root / "second")
        self.assertTrue(torch.equal(result["test"], again["test"]))

    def test_pg19_corrupt_download_is_rejected(self):
        expected = b"valid text"
        item = {
            "name": "train/1.txt",
            "generation": "5",
            "size": str(len(expected)),
            "md5Hash": base64.b64encode(hashlib.md5(expected).digest()).decode(),
        }
        with (
            patch("adaptive_quant.data._pg19_objects", return_value=iter([item])),
            patch("adaptive_quant.data._read_url", return_value=b"bad data"),
        ):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                next(_pg19_documents({}, "train", self.root))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_demo_is_reproducible_and_exposes_quantizable_linear_modules(self):
        config = {"seed": 23, "model": {"kind": "demo", "device": "cpu", "max_length": 64}}
        rng = torch.get_rng_state().clone()
        first, tokenizer, metadata = load_model(config)
        second, _, other_metadata = load_model(config)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(metadata["state_sha256"], other_metadata["state_sha256"])
        self.assertFalse(metadata["pretrained"])
        self.assertEqual(first.dtype, torch.float32)
        self.assertEqual(tokenizer.vocab_size, 64)
        names = [name for name, module in first.named_modules() if isinstance(module, torch.nn.Linear)]
        self.assertIn("model.layers.0.self_attn.q_proj", names)
        self.assertIn("model.layers.1.mlp.down_proj", names)
        self.assertEqual(len(names), 15)
        self.assertTrue(torch.equal(first.lm_head.weight, second.lm_head.weight))

    def test_model_cannot_see_future_tokens(self):
        model, _, _ = load_model({"kind": "demo", "device": "cpu", "max_length": 16})
        tokens = torch.tensor([[3, 4, 5, 6, 7, 8]])
        modified = tokens.clone()
        modified[:, 3:] = torch.tensor([[30, 40, 50]])
        with torch.no_grad():
            original_logits = model(tokens).logits
            altered_logits = model(modified).logits
        torch.testing.assert_close(original_logits[:, :3], altered_logits[:, :3], rtol=0, atol=0)
        self.assertFalse(torch.allclose(original_logits[:, 3:], altered_logits[:, 3:]))

    def test_demo_rejects_padding_and_too_long_input(self):
        model = TinyCausalLM(max_length=4)
        with self.assertRaisesRegex(ValueError, "unpadded"):
            model(torch.ones(1, 4, dtype=torch.long), attention_mask=torch.tensor([[1, 1, 0, 0]]))
        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            model(torch.ones(1, 5, dtype=torch.long))

    def test_optional_demo_training_is_deterministic_and_labeled(self):
        config = {
            "kind": "demo",
            "device": "cpu",
            "hidden_size": 16,
            "intermediate_size": 24,
            "train_steps": 3,
            "train_seq_len": 8,
            "train_batch_size": 2,
        }
        first, _, metadata = load_model(config)
        _, _, second = load_model(config)
        self.assertEqual(metadata["state_sha256"], second["state_sha256"])
        self.assertEqual(metadata["training"]["steps"], 3)
        self.assertTrue(torch.isfinite(torch.tensor(metadata["training"]["last_loss"])))
        self.assertFalse(first.training)

    def test_hf_backend_pins_tokenizer_revision_and_disables_cache(self):
        calls = {}
        model = TinyCausalLM()
        model.config._commit_hash = "b" * 40

        def load_weights(name, **kwargs):
            calls["model"] = (name, kwargs)
            return model

        def load_tokenizer(name, **kwargs):
            calls["tokenizer"] = (name, kwargs)
            return TinyTokenizer()

        fake = SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_weights),
            AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        )
        with patch.dict("sys.modules", {"transformers": fake}):
            loaded, _, metadata = load_model({"kind": "hf", "name": "example/model", "device": "cpu"})
        self.assertEqual(calls["model"][1]["torch_dtype"], torch.float32)
        self.assertFalse(calls["model"][1]["trust_remote_code"])
        self.assertEqual(calls["tokenizer"][1]["revision"], "b" * 40)
        self.assertTrue(metadata["revision_is_immutable"])
        self.assertFalse(loaded.config.use_cache)

    def test_hf_default_is_llama_2_7b(self):
        calls = []
        fake = SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=lambda name, **kwargs: calls.append(name) or TinyCausalLM()
            ),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: TinyTokenizer()),
        )
        with patch.dict("sys.modules", {"transformers": fake}):
            load_model({"kind": "hf", "device": "cpu"})
        self.assertEqual(calls, ["meta-llama/Llama-2-7b-hf"])


if __name__ == "__main__":
    unittest.main()
