"""Camera preview and ONNX session contracts using an in-memory prediction."""

import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from harbour_fl.vision import preprocessing
from harbour_fl.vision.config import load_config
from harbour_fl.vision.yolo import YoloDetector
from PIL import Image
from test_detection import configuration


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = configuration(self.root, cache=False)
        self.ort = Mock()
        self.session = self.ort.InferenceSession.return_value
        self.session.get_inputs.return_value = [
            SimpleNamespace(type="tensor(float)", name="pixels", shape=[1, 3, 32, 32])
        ]
        self.session.get_outputs.return_value = [SimpleNamespace(type="tensor(float)", shape=[1, 5, 1])]
        self.session.run.return_value = [np.array([16, 16, 16, 8, 0.9], dtype=np.float32).reshape(1, 5, 1)]
        self.enterContext(patch.dict(sys.modules, onnxruntime=self.ort))
        self.enterContext(
            patch.dict(os.environ, HARBOUR_FL_DETECTOR_ENABLED="true", HARBOUR_FL_DETECTOR_CONFIG=str(self.config))
        )
        self.addCleanup(preprocessing.processor.cache_clear)

    def command(self, *args, code=0):
        with (
            patch.object(sys, "argv", ["vision", *args]),
            redirect_stdout(io.StringIO()) as output,
            self.assertRaises(SystemExit) as stopped,
        ):
            runpy.run_module("harbour_fl.vision.__main__", run_name="__main__")
        self.assertEqual(stopped.exception.code, code)
        return json.loads(output.getvalue()) if code == 0 else None

    def test_preview_reports_original_coordinates_and_writes_exact_crop(self):
        image = self.root / "input.png"
        Image.new("RGB", (64, 32), "red").save(image)
        self.assertEqual(self.command("enabled"), 1)
        self.assertEqual(self.command("check", "--config", str(self.config))["input_size"], 32)
        self.command("preview", code=2)
        result = self.command("preview", "--image", str(image), "--output", str(self.root))
        self.assertEqual(result["box"], [16, 8, 48, 24])
        self.assertEqual(json.loads((self.root / "detection.json").read_text())["box"], result["box"])
        with Image.open(self.root / "crop.png") as crop:
            self.assertEqual(crop.size, (32, 16))
            self.assertEqual(crop.getpixel((0, 0)), (255, 0, 0))
        pixels = self.session.run.call_args.args[1]["pixels"]
        self.assertEqual(pixels.shape, (1, 3, 32, 32))
        np.testing.assert_allclose(pixels[0, :, 0, 0], 114 / 255)
        np.testing.assert_array_equal(pixels[0, :, 16, 16], [1, 0, 0])
        self.assertEqual(self.ort.InferenceSession.call_args.kwargs["providers"], ["CPUExecutionProvider"])

    def test_rejects_incompatible_runtime_geometry_and_changed_weights(self):
        config = load_config(self.config)
        for accessor, reason in [
            (self.session.get_inputs, "static batch"),
            (self.session.get_outputs, "detection-only"),
        ]:
            accessor.side_effect = [[]]
            with self.assertRaisesRegex(ValueError, reason):
                YoloDetector(config)
            accessor.side_effect = None
        config.model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "weights changed"):
            YoloDetector(config)
        self.assertEqual(self.ort.InferenceSession.call_count, 2)

    def test_unwritable_cache_keeps_inference_available_and_counts_real_calls(self):
        config = configuration(self.root, cache=True)
        with patch.dict(os.environ, HARBOUR_FL_DETECTOR_CONFIG=str(config), HARBOUR_FL_DETECTOR_CACHE=str(self.config)):
            before = preprocessing.detection_counters()
            for _ in range(2):
                _, metadata = preprocessing.crop_camera(Image.new("RGB", (32, 32)))
                self.assertEqual(metadata["outcome"], "cropped")
                self.assertFalse(metadata["cache_hit"])
            delta = preprocessing.detection_delta(before)
            self.assertEqual(delta["camera_detection_inferences"], 2)
            self.assertEqual(delta["camera_detection_cache_hits"], 0)
            self.assertEqual(self.session.run.call_count, 2)
