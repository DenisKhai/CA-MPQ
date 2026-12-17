"""Data-only invariants for the independent confirmation experiment."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

PATH = Path(__file__).resolve().parents[1] / "scripts/prepare_enhancement_data.py"
SPEC = importlib.util.spec_from_file_location("enhancement_data", PATH)
data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(data)


class IntegerTokenizer:
    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("Artificial tokens are prohibited")
        return [int(value) for value in text.split()]


def document(identity, first):
    text = " ".join(str(value) for value in range(first, first + 2049))
    return {
        "id": identity,
        "text": text,
        "source_split": "train",
        "source_revision": "fixture",
        "raw_sha256": data.sha(text.encode()),
    }


class EnhancementDataTests(unittest.TestCase):
    def test_fixed_exclusions_without_saved_runs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "configs/excluded_documents.json"
            path.parent.mkdir()
            path.write_bytes((data.ROOT / "configs/excluded_documents.json").read_bytes())
            exclusions = data.old_exclusions(root)

        wiki_ids, digests = data.exclusion_sets(exclusions, "wikitext2")
        pg_ids, pg_digests = data.exclusion_sets(exclusions, "pg19")
        self.assertEqual(
            wiki_ids,
            {
                "article:0:= Valkyria Chronicles III =",
                "article:0:= Homarus gammarus =",
                "article:0:= Robert Boulter =",
                "article:1:= Du Fu =",
            },
        )
        self.assertEqual(pg_ids, {"train/10.txt", "validation/1022.txt", "test/10146.txt"})
        self.assertEqual(digests, pg_digests)
        self.assertEqual(len(digests), 10)
        records = sorted(
            (row["dataset"], row["id"], row["sha256"], row["raw_sha256"]) for row in exclusions["documents"]
        )
        self.assertEqual(
            data.sha(json.dumps(records).encode()),
            "06955542c60661740534281d20ba17e7c43a1e69b0f10c854fee4ca86abf8424",
        )

    def test_invalid_document_exclusions_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "configs/excluded_documents.json"
            path.parent.mkdir()
            records = data.old_exclusions()["documents"]
            for invalid in (
                records[:-1],
                [records[1], *records[1:]],
                [{**records[0], "raw_sha256": None}, *records[1:]],
                [*records[:-1], {**records[-1], "sha256": "short"}],
            ):
                path.write_text(json.dumps({"documents": invalid}), encoding="utf-8")
                with self.subTest(records=invalid), self.assertRaises(ValueError):
                    data.old_exclusions(root)

    def test_old_id_hash_and_new_document_exclusions(self):
        by_id, by_hash, new_a, duplicate_a, new_b = [
            document(name, offset)
            for name, offset in (
                ("old-id", 0),
                ("other-old-id", 3000),
                ("new-a", 6000),
                ("duplicate-a", 6000),
                ("new-b", 9000),
            )
        ]
        result, metadata = data.select_split(
            iter([by_id, by_hash, new_a, duplicate_a, new_b]),
            IntegerTokenizer(),
            "wikitext2",
            "search",
            2,
            512,
            1,
            20261215,
            {"old-id"},
            {data.normalized_sha(by_hash["text"])},
            set(),
            set(),
        )
        self.assertEqual([row["id"] for row in metadata["documents"]], ["new-a", "new-b"])
        self.assertEqual(tuple(result.shape), (2, 513))

    def test_block_cap_offsets_targets_and_determinism(self):
        documents = [document("a", 0), document("b", 5000)]
        arguments = (IntegerTokenizer(), "wikitext2", "calibration", 4, 512, 2, 20261215)
        first, metadata = data.select_split(iter(documents), *arguments, set(), set(), set(), set())
        second, _ = data.select_split(iter(documents), *arguments, set(), set(), set(), set())
        self.assertTrue(torch.equal(first, second))
        self.assertEqual([row["blocks"] for row in metadata["documents"]], [2, 2])
        for index, row in enumerate(metadata["rows"]):
            offset = row["token_offset"]
            self.assertEqual(offset % 512, 0)
            self.assertEqual(row["target_token_range"], [offset + 1, offset + 513])
            self.assertTrue(torch.equal(first[index, 1:], first[index, :-1] + 1))
        self.assertEqual(len({(row["document_id"], row["token_offset"]) for row in metadata["rows"]}), 4)

    def test_train_calibration_search_are_disjoint(self):
        seen_ids, seen_hashes = set(), set()
        documents = [document("a", 0), document("b", 5000), document("c", 10000)]
        _, calibration = data.select_split(
            iter(documents),
            IntegerTokenizer(),
            "wikitext2",
            "calibration",
            2,
            512,
            2,
            20261215,
            set(),
            set(),
            seen_ids,
            seen_hashes,
        )
        _, search = data.select_split(
            iter(documents),
            IntegerTokenizer(),
            "wikitext2",
            "search",
            2,
            512,
            1,
            20261215,
            set(),
            set(),
            seen_ids,
            seen_hashes,
        )
        self.assertEqual({row["id"] for row in calibration["documents"]}, {"a"})
        self.assertEqual({row["id"] for row in search["documents"]}, {"b", "c"})

    def test_insufficient_document_diversity_fails(self):
        with self.assertRaises(ValueError):
            data.select_split(
                iter([document("a", 0)]),
                IntegerTokenizer(),
                "wikitext2",
                "calibration",
                3,
                512,
                2,
                20261215,
                set(),
                set(),
                set(),
                set(),
            )


if __name__ == "__main__":
    unittest.main()
