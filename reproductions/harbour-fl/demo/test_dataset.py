"""Exercise dataset selection and integrity checks without accessing the network."""

import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from demo import dataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.local = root / "prepared"
        self.cache = root / "cache" / "release"
        self.enterContext(patch.multiple(dataset, LOCAL=self.local, CACHE=self.cache))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.fetch = self.enterContext(patch.object(dataset, "urlopen"))

    def test_demo_and_source_overrides_take_precedence(self):
        for folder in (self.local, self.local.parent / "source", self.local.parent / "demo"):
            folder.mkdir()
            (folder / "preparation.json").write_text("{}")
        self.assertEqual(dataset.resolve(demo=True), self.local)
        os.environ["HARBOUR_FL_SOURCE_DATA"] = str(self.local.parent / "source")
        os.environ["HARBOUR_FL_DEMO_DATA"] = str(self.local.parent / "demo")
        self.assertEqual(dataset.resolve(demo=True).name, "demo")
        self.assertEqual(dataset.resolve().name, "source")
        os.environ["HARBOUR_FL_DEMO_DATA"] = str(self.local.parent / "missing")
        with self.assertRaises(FileNotFoundError):
            dataset.resolve(demo=True)
        self.fetch.assert_not_called()

    def test_bad_download_never_publishes_cache(self):
        self.fetch.return_value = io.BytesIO(b"incomplete")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            dataset.resolve()
        self.assertFalse(self.cache.exists())

    def test_cached_features_are_verified_without_downloading_again(self):
        manifest = json.dumps({"files": {"sample": hashlib.sha256(b"features").hexdigest()}}).encode()
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as data:
            data.writestr("prepared/preparation.json", manifest)
            data.writestr("prepared/sample", b"features")
        self.fetch.return_value = io.BytesIO(archive.getvalue())
        with patch.multiple(
            dataset,
            SHA256=hashlib.sha256(archive.getvalue()).hexdigest(),
            MANIFEST_SHA256=hashlib.sha256(manifest).hexdigest(),
        ):
            self.assertEqual(dataset.resolve(), self.cache)
            self.assertEqual(dataset.resolve(demo=True), self.cache)
            (self.cache / "sample").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                dataset.resolve()
            (self.cache / "preparation.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected Croatia manifest"):
                dataset.resolve()
        self.fetch.assert_called_once()
