"""Exercise preparation helpers with temporary codegen and image fixtures."""

import contextlib
import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from PIL import Image


def load_tool(name):
    path = Path(__file__).resolve().parents[2] / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compute_flash = load_tool("compute_flash")
extract_snapshot = load_tool("extract_snapshot")
packs = load_tool("prepare_sample_pack")


class FlashTests(unittest.TestCase):
    def test_widths_dimensions_and_non_const_exclusion(self):
        arrays = {}
        cases = (
            ("char", 6),
            ("signed char", 6),
            ("unsigned char", 6),
            ("int8_t", 6),
            ("uint8_t", 6),
            ("int16_t", 12),
            ("uint16_t", 12),
            ("int32_t", 24),
            ("uint32_t", 24),
            ("float", 24),
            ("double", 48),
        )
        for name, expected in cases:
            with self.subTest(ctype=name):
                compute_flash.sum_const_arrays(f"const {name} x[2][3];", arrays)
                self.assertEqual(arrays.pop("x"), expected)
        compute_flash.sum_const_arrays("float mutable[32];\nconst unknown x[4];", arrays)
        self.assertEqual(arrays, {})

    def test_duplicate_and_conflicting_declarations(self):
        arrays = {}
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            compute_flash.sum_const_arrays("const float w[3];\nconst float w[3];\nconst float w[2];", arrays)
        self.assertEqual(arrays, {"w": 12})
        self.assertIn("conflicting sizes", errors.getvalue())

    def test_cli_missing_and_generated_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(compute_flash, "__file__", str(root / "tools/compute_flash.py")),
                patch.object(sys, "argv", ["compute_flash.py", "model"]),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(compute_flash.main(), 2)
                (root / "codegen-model/include").mkdir(parents=True)
                (root / "codegen-model/source").mkdir()
                (root / "codegen-model/include/genModel.h").write_text("const float w[3];\n")
                (root / "codegen-model/source/genModel.c").write_text("const float w[3];\nconst char b[2];\n")
                self.assertEqual(compute_flash.main(), 0)
                self.assertIn("u32 = 14;", (root / "codegen-model/flash_bytes.zig").read_text())
            with patch.object(sys, "argv", ["compute_flash.py"]), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(compute_flash.main(), 2)


class SnapshotTests(unittest.TestCase):
    def generate(self, source, header):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "codegen-model"
            (folder / "include").mkdir(parents=True)
            (folder / "source").mkdir()
            (folder / "source/genModel.c").write_text(source)
            (folder / "include/genModel.h").write_text(header)
            with (
                patch.object(extract_snapshot, "__file__", str(root / "tools/extract_snapshot.py")),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(extract_snapshot.extract("model"), 0)
            return (folder / "source/te_snapshot.c").read_text()

    def test_forward_only_stub(self):
        generated = self.generate("invoke_inf();", "")
        self.assertIn("void te_snapshot_weights(void)", generated)
        self.assertIn("return 0;", generated)

    def test_trainable_storage_sizes_and_classification(self):
        generated = self.generate(
            "v2_weight[i] -= gradient;\nv9_bias[i] -= gradient;",
            "unsigned char weight2[4];\nint32_t bias9[2];\n"
            "unsigned char *v2_weight = weight2;\nint32_t *v9_bias = bias9;\n",
        )
        self.assertIn("weight2", generated)
        self.assertIn("bias9", generated)
        self.assertIn("Total snapshot size: 12 bytes.", generated)
        self.assertRegex(generated, r"X\(weight2\s*,\s*4, 0, 1\)")
        self.assertRegex(generated, r"X\(bias9\s*,\s*8, 1, 0\)")
        self.assertIn("te_reset_weights_to_initial", generated)

    def test_missing_codegen(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(extract_snapshot, "__file__", str(Path(tmp) / "tools/extract_snapshot.py")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(extract_snapshot.extract("missing"), 2)


class SamplePackTests(unittest.TestCase):
    def test_output_path_guard(self):
        root = Path.cwd()
        self.assertEqual(packs.require_local_output(root / "samples", "output"), root / "samples")
        for path in (root, root.parent, root / "../external"):
            with self.subTest(path=path), self.assertRaisesRegex(SystemExit, "must be a child"):
                packs.require_local_output(path, "output")

    def test_seeded_selection_is_repeatable_and_without_duplicates(self):
        paths = {Path(str(i)) for i in range(20)}
        selected = packs.choose(paths, 10, random.Random(42), "person")
        self.assertEqual(selected, packs.choose(paths, 10, random.Random(42), "person"))
        self.assertEqual(len(set(selected)), 10)
        with self.assertRaisesRegex(SystemExit, "not enough"):
            packs.choose(paths, 21, random.Random(42), "person")

    def test_coco_labels_and_invalid_annotations(self):
        data = {
            "images": [{"id": 1, "file_name": "dir/person.jpg"}, {"id": 2, "file_name": "scene.jpg"}, None],
            "categories": [{"id": 4, "name": "Person"}],
            "annotations": [{"image_id": 1, "category_id": 4}, {"category_id": "invalid"}, None],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annotations.json"
            path.write_text(json.dumps(data))
            self.assertEqual(
                packs.labels_from_coco_instances(path, Path("images")),
                ({Path("images/person.jpg")}, {Path("images/scene.jpg")}),
            )
            data["categories"] = []
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(SystemExit, "no person category"):
                packs.labels_from_coco_instances(path, Path("images"))

    def test_download_cache_success_and_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "image.jpg"
            with patch.object(packs.urllib.request, "urlopen", return_value=io.BytesIO(b"image")) as request:
                self.assertTrue(packs.download_file("https://example.invalid/image", dst))
                self.assertEqual(dst.read_bytes(), b"image")
                self.assertFalse(packs.download_file("https://example.invalid/image", dst))
                request.assert_called_once()
            with (
                patch.object(packs.urllib.request, "urlopen", side_effect=urllib.error.URLError("unavailable")),
                self.assertRaisesRegex(SystemExit, "download failed"),
            ):
                packs.download_file("https://example.invalid/image", dst, force=True)
            self.assertEqual(dst.read_bytes(), b"image")
            self.assertFalse(dst.with_suffix(".jpg.tmp").exists())

    def test_image_pack_has_rgb_crops_and_resolvable_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "input.png"
            source = Image.new("L", (256, 64), color=0)
            source.paste(128, (96, 0, 160, 64))
            source.save(image)
            out = root / "pack"
            packs.populate_pack(out, "fixture", {"train/person": [image], "test/scene": [image]}, 85)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["source"], "fixture")
            for split, label in (("train", "person"), ("test", "scene")):
                entry = manifest["datasets"]["person-vs-scene"][split][label][0]
                with Image.open(out / entry["path"]) as result:
                    self.assertEqual(result.size, (128, 128))
                    self.assertEqual(result.mode, "RGB")
                    for point in ((16, 64), (64, 64), (112, 64)):
                        self.assertLessEqual(abs(result.getpixel(point)[0] - 128), 3)
            self.assertFalse(out.with_name("pack.tmp").exists())


if __name__ == "__main__":
    unittest.main()
