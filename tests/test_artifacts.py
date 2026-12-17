"""Integrity checks for the metadata shared by quantization and evaluation."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adaptive_quant.artifacts import file_sha256, write_json


class ArtifactTests(unittest.TestCase):
    def test_roundtrip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data/metadata.json"
            payload = {"name": "Проверка", "loss": 1.0, "tokens": 512}
            write_json(path, payload)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), payload)
            self.assertEqual(file_sha256(path), hashlib.sha256(path.read_bytes()).hexdigest())

    def test_invalid_result_keeps_previous_file_and_cleans_up(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            write_json(path, {"loss": 1.5})
            previous = path.read_bytes()
            with self.assertRaises(ValueError):
                write_json(path, {"loss": float("nan")})
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(path.parent.iterdir()), [path])
