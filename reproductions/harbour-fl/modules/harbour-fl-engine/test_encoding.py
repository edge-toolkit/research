"""End-to-end preparation with tiny local audio and camera encoders."""

import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from harbour_fl import prepare, pretrained_assets, pretrained_data, pretrained_inputs, pretrained_model
from harbour_fl.provenance import file_hash
from PIL import Image


def camera_model(*, weights):
    if weights is not None:
        raise ValueError("Expected local weights")
    model = torch.nn.Module()
    model.features = torch.nn.Conv2d(3, 960, 1, stride=32)
    return model


class EncodingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        audio = self.root / "audio.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setparams((2, 2, 16000, 0, "NONE", ""))
            stream.writeframes(np.tile(np.array([8192, 0], dtype="<i2"), 1024).tobytes())
        image = self.root / "camera.png"
        Image.new("RGB", (240, 320), "gray").save(image)
        self.row = {"audio": str(audio), "image": str(image), "start": 0, "end": 0.064, "segment_id": "a"}

    def test_resampling_and_noise_preserve_the_other_modality(self):
        def pair(condition, seed=3):
            return pretrained_inputs.materialize(self.row, condition, seed)

        clean, image = pair("clean")
        self.assertEqual(clean.shape, (2048,))
        self.assertAlmostEqual(float(clean[100]), 0.125, places=3)
        self.assertEqual(image.shape, (3, 224, 224))
        noisy, same_image = pair("audio-snr10")
        self.assertTrue(torch.equal(image, same_image))
        self.assertAlmostEqual(float(clean.square().mean() / (noisy - clean).square().mean()), 10, places=4)
        same_audio, noisy_image = pair("image-noise010")
        self.assertTrue(torch.equal(clean, same_audio))
        self.assertFalse(torch.equal(image, noisy_image))
        self.assertTrue(torch.equal(noisy_image, pair("image-noise010")[1]))
        self.assertFalse(torch.equal(noisy_image, pair("image-noise010", 4)[1]))
        for end, reason in [(1, "exceeds recording"), (0.001, "invalid or silent")]:
            with self.assertRaisesRegex(ValueError, reason):
                pretrained_inputs.decode_audio(dict(self.row, end=end))

    def test_cli_encodes_all_splits_reuses_verified_cache_and_rejects_changes(self):
        package = self.root / "efficientat"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "model.py").write_text(
            "from torch import nn\n"
            "def get_model(pretrained_name, width_mult):\n"
            "    model = nn.Module()\n"
            "    model.features = nn.Conv2d(1, 960, 1, stride=32)\n"
            "    return model\n"
        )
        audio = torch.nn.Module()
        audio.features = torch.nn.Conv2d(1, 960, 1, stride=32)
        torch.save(audio.state_dict(), self.root / "mn10_as.pt")
        torch.save(camera_model(weights=None).state_dict(), self.root / "mobilenet_v3_large.pth")
        files = {
            p.relative_to(self.root).as_posix(): {"sha256": file_hash(p)} for p in self.root.rglob("*") if p.is_file()
        }
        rows = [
            dict(self.row, split=split, client=f"client-{i}", segment_id=str(i), label="ab"[i % 2])
            for i, split in enumerate(["train", "train", "train", "val", "test"], 1)
        ]
        data = {"rows": rows, "labels": ["a", "b"], "fingerprint": "source", "scope": "test"}
        output = self.root / "prepared"
        args = [
            "prepare",
            "--dataset",
            str(self.root),
            "--assets",
            str(self.root),
            "--output",
            str(output),
            "--device",
            "cpu",
        ]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        with (
            patch.object(pretrained_assets, "identity", return_value={"files": files}),
            patch.object(pretrained_model, "mobilenet_v3_large", camera_model),
            patch.object(prepare, "import_dataset", return_value=data),
            patch.dict(sys.modules),
            patch.object(sys, "argv", args),
            patch.dict(os.environ, HARBOUR_FL_DETECTOR_ENABLED="false"),
            torch.random.fork_rng(devices=[]),
        ):
            prepare.main()
            encoders = pretrained_model.Encoders(self.root)
            self.assertFalse(encoders.training)
            self.assertFalse(any(p.requires_grad for p in encoders.parameters()))
            for i in range(1, 4):
                for split, expected in [("train", i), ("val", 4)]:
                    rows = pretrained_data.load_rows(output, output / f"clients/vessel_{i}/{split}_manifest.csv")
                    self.assertEqual([r["segment_id"] for r in rows], [str(expected)])
            test = pretrained_data.load_rows(output, output / "test_manifest.csv")
            self.assertEqual(test[0]["segment_id"], "5")
            with np.load(test[0]["feature"]) as archive:
                self.assertEqual(
                    set(archive.files), {f"{c}_{m}" for c in prepare.FEATURE_CONDITIONS for m in ("audio", "image")}
                )
                self.assertTrue(all(archive[k].shape == (960,) for k in archive.files))
            with patch.object(prepare, "Encoders") as create:
                cached = prepare.encode(data, output, self.root, "cpu")
                self.assertEqual(cached, json.loads((output / "preparation.json").read_text()))
                create.assert_not_called()
            with self.assertRaisesRegex(ValueError, "settings changed"):
                prepare.encode(data, output, self.root, "cpu", seed=300)
            Path(test[0]["feature"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "prepared artifact changed"):
                prepare.encode(data, output, self.root, "cpu")

    @patch.dict(os.environ, HARBOUR_FL_DETECTOR_ENABLED="false", HARBOUR_FL_IO_READ_DELAY_MS="0")
    def test_rejects_bad_feature_archives_and_invalid_delay_before_training(self):
        path = self.root / "features.npz"
        rows = [{"feature": path, "label": "a"}]
        for malformed in [np.ones(959), np.full(960, np.nan)]:
            np.savez(path, clean_audio=malformed, clean_image=np.ones(960))
            with self.assertRaisesRegex(ValueError, "invalid pretrained feature"):
                pretrained_data.materialize(rows, ["a"], torch, {})
        for value in ("-1", "nan", "5001", "invalid"):
            with (
                patch.dict(os.environ, HARBOUR_FL_IO_READ_DELAY_MS=value),
                self.assertRaisesRegex(RuntimeError, "IO_READ_DELAY"),
            ):
                pretrained_data.materialize(rows, ["a"], torch, {})
        with (
            patch.dict(os.environ, HARBOUR_FL_DETECTOR_ENABLED="true"),
            self.assertRaisesRegex(ValueError, "complete images"),
        ):
            pretrained_data.materialize(rows, ["a"], torch, {})
        with self.assertRaisesRegex(ValueError, "simultaneous"):
            pretrained_data.materialize(rows, ["a"], torch, {"audio_snr_db": 10, "image_noise_std": 0.1})

    def test_generated_encoder_support_files_match_pinned_hashes_offline(self):
        manifest = pretrained_assets.identity()
        files = {name: item for name, item in manifest["files"].items() if name.endswith(("/__init__.py", "/width.py"))}
        self.assertEqual(len(files), 2)
        with (
            patch.object(pretrained_assets, "identity", return_value={"files": files}),
            patch.object(sys, "argv", ["assets", "--output", str(self.root)]),
            patch("urllib.request.urlopen") as download,
        ):
            pretrained_assets.main()
            pretrained_assets.main()
            download.assert_not_called()
            for name, item in files.items():
                self.assertEqual(file_hash(self.root / name), item["sha256"])

    def test_malformed_segments_and_incomplete_outputs_are_rejected(self):
        import csv

        from harbour_fl import prepare_dataset

        row = {
            "event_id": "one",
            "segment_id": "segment",
            "path": self.row["audio"],
            "label": "passenger",
            "camera_image_output_path": "camera.png",
            "segment_start_sec": 0,
            "segment_end_sec": 1,
            "is_usable": "1",
        }
        manifest = self.root / "segment_manifest.csv"
        target = self.root / "prepared"
        for changes, reason in [
            ({"label": "unknown"}, "inconsistent label"),
            ({"segment_end_sec": 0}, "segment bounds"),
            ({"event_id": ""}, "event identifier"),
            ({"is_usable": "false"}, "no usable"),
            ({"camera_image_output_path": "absent.jpg"}, "no usable"),
        ]:
            with manifest.open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
                writer.writerow({**row, **changes})
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                prepare_dataset.prepare(self.root, target)
        target.mkdir(exist_ok=True)
        (target / "partial").touch()
        with self.assertRaisesRegex(ValueError, "nonempty"):
            prepare_dataset.prepare(self.root, target)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            prepare_dataset.unique_existing([manifest, target / "partial"])

    def test_rejects_modified_dataset_and_source_evidence(self):
        from harbour_fl import prepare_dataset
        from harbour_fl.provenance import digest

        path = self.root / "dataset.json"
        source = Path(self.row["image"])
        data = {"source_files": {str(source): file_hash(source)}}
        data["fingerprint"] = digest(data)
        path.write_text(json.dumps(data))
        self.assertEqual(prepare_dataset.load_dataset(self.root), data)
        source.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source asset changed"):
            prepare_dataset.load_dataset(self.root, verify_files=True)
        path.write_text(json.dumps(dict(data, extra="unexpected")))
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            prepare_dataset.load_dataset(self.root)
