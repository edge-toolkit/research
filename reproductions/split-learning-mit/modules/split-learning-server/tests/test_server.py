"""Exercise the adapter with the pinned upstream CNN/protocol, real Torch and ONNX, and synthetic MNIST."""

import copy
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[3]
UPSTREAM = PROJECT / "upstream/packages/split-learning-demo/src"
if not UPSTREAM.is_dir():
    raise RuntimeError("Pinned upstream source is missing; run mise run setup:submodule before testing")
SPEC = importlib.util.spec_from_file_location(
    "split_learning_server", PROJECT / "modules/split-learning-server/pkg/split_learning_server.py"
)
server = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", [str(UPSTREAM), *sys.path]):
    SPEC.loader.exec_module(server)


class Storage:
    """Implement just the storage operations supplied by the runner, without a Core SDK or hub."""

    agent_id = "test-server"

    def __init__(self):
        self.objects = {}
        self.requests = []

    def get(self, agent_id, key):
        self.requests.append((agent_id, key))
        return self.objects.get((agent_id, key))

    def put(self, key, data):
        self.objects[self.agent_id, key] = data


class TinyMnist(torch.utils.data.Dataset):
    """Use local images with the adapter's real augmentation and DataLoader."""

    def __init__(self, transform):
        self.transform = transform

    def __len__(self):
        return 3

    def __getitem__(self, index):
        pixels = np.full((28, 28), index * 80, dtype=np.uint8)
        return {"image": self.transform(Image.fromarray(pixels)), "label": index}


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        environment = patch.dict(
            os.environ,
            {
                "SPLIT_LEARNING_ACCELERATOR": "cpu",
                "SPLIT_LEARNING_BATCH_SIZE": "2",
                "SPLIT_LEARNING_LEARNING_RATE": "0.05",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        torch.manual_seed(42)
        server._state.clear()
        self.addCleanup(server._state.clear)
        self.storage = Storage()
        server.init(None, self.storage)

    def message(self, kind, data=None, raw=None):
        return server.WSMessage(type=kind, data=data or {}, raw=raw or {})

    def dispatch(self, message):
        result = server.on_binary_frame(server.encode_message_b64(message))
        return server.decode_message_b64(result) if result is not None else None

    def activations(self, batch=2):
        return torch.linspace(-1, 1, batch * 16 * 7 * 7).reshape(batch, 16, 7, 7)

    def training_message(self, activations=None):
        activations = self.activations() if activations is None else activations
        labels = torch.tensor([1, 8], dtype=torch.int64)
        return self.message(
            server.MessageType.ACTIVATIONS_AND_LABELS,
            {"tensor_shape": list(activations.shape)},
            {"tensor": server.serialize_tensor(activations), "labels": server.serialize_tensor(labels)},
        )

    def inference_message(self, activations=None):
        activations = self.activations() if activations is None else activations
        return self.message(
            server.MessageType.ACTIVATIONS,
            {"tensor_shape": list(activations.shape)},
            {"tensor": server.serialize_tensor(activations)},
        )

    def test_initialization_uses_one_cpu_device_and_configured_optimizer(self):
        self.assertEqual(server._state["batch_size"], 2)
        self.assertEqual(server._state["fabric"].device.type, "cpu")
        self.assertEqual(server._state["fabric"].world_size, 1)
        self.assertEqual(server._state["optimizer"].param_groups[0]["lr"], 0.05)
        self.assertFalse(server._state["trained"])
        self.assertIsNone(server._state["batches"])
        self.assertEqual(server._state["epoch_loss"], (0.0, 0))

    def test_invalid_configuration_fails_before_training(self):
        for name, value in (("SPLIT_LEARNING_LEARNING_RATE", "bad"), ("SPLIT_LEARNING_BATCH_SIZE", "bad")):
            with self.subTest(name=name), patch.dict(os.environ, {name: value}), self.assertRaises(ValueError):
                server.init(None, self.storage)

    def test_unknown_and_undecodable_frames_do_not_change_the_model(self):
        model = server._state["model"]
        for frame in (b"", b"\xff", b"not a message"):
            with self.subTest(frame=frame):
                self.assertIsNone(server.on_binary_frame(frame))
        self.assertIsNone(self.dispatch(self.message(server.MessageType.LABELS)))
        self.assertIs(server._state["model"], model)
        self.assertFalse(server._state["trained"])

    def test_batch_requests_reuse_the_stream_and_advance_epochs(self):
        def dataset(*, split, transform):
            self.assertEqual(split, "train")
            return TinyMnist(transform)

        with patch.object(server.datasets, "mnist", side_effect=dataset) as load_dataset:
            first = self.dispatch(self.message(server.MessageType.REQUEST_BATCH))
            stream = server._state["batches"]
            self.addCleanup(stream.close)
            second = self.dispatch(self.message(server.MessageType.REQUEST_BATCH))
            server._state["epoch_loss"] = (6.0, 2)
            with self.assertLogs(server._logger, level="INFO") as logs:
                third = self.dispatch(self.message(server.MessageType.REQUEST_BATCH))
            load_dataset.assert_called_once()
        self.assertIs(server._state["batches"], stream)
        self.assertEqual(server._state["epoch_loss"], (0.0, 0))
        self.assertIn("mean loss 3.0000", "\n".join(logs.output))
        observed_labels = []
        for reply, size in ((first, 2), (second, 1), (third, 2)):
            with self.subTest(size=size):
                self.assertEqual(reply.type, server.MessageType.BATCH)
                self.assertEqual(reply.data, {"images_shape": [size, 1, 28, 28], "labels_shape": [size]})
                images = server.deserialize_tensor(reply.raw["images"]).reshape(size, 1, 28, 28)
                labels = server.deserialize_tensor(reply.raw["labels"], dtype=torch.int64)
                self.assertTrue(torch.isfinite(images).all())
                self.assertEqual(labels.numel(), size)
                if reply is not third:
                    observed_labels.extend(labels.reshape(-1).tolist())
                for image, label in zip(images, labels.reshape(-1), strict=True):
                    expected_max = (label.item() * 80 / 255 - 0.1307) / 0.3081
                    self.assertAlmostEqual(image.max().item(), expected_max, places=5)
        self.assertEqual(sorted(observed_labels), [0, 1, 2])

    def test_training_returns_valid_cut_gradients_and_updates_weights(self):
        model = server._state["unwrapped_model"]
        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = 0
        reference = copy.deepcopy(model).eval()
        model.eval()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        activations = self.activations()
        labels = torch.tensor([1, 8], dtype=torch.int64)
        reply = self.dispatch(self.training_message(activations))
        self.assertEqual(reply.type, server.MessageType.GRADS)
        self.assertEqual(reply.data["tensor_shape"], list(activations.shape))
        gradients = server.deserialize_tensor(reply.raw["tensor"]).reshape_as(activations)
        self.assertTrue(torch.isfinite(gradients).all())
        self.assertGreater(gradients.abs().max().item(), 0)
        self.assertTrue(any(not torch.equal(before[key], value) for key, value in model.state_dict().items()))
        self.assertTrue(server._state["trained"])
        self.assertTrue(model.training)
        self.assertEqual(server._state["epoch_loss"][1], 1)
        self.assertAlmostEqual(server._state["epoch_loss"][0], reply.data["loss"])
        # A numerical loss derivative checks the returned gradient independently of the adapter's backward call.
        index = gradients.abs().flatten().argmax().item()
        plus, minus = activations.clone(), activations.clone()
        epsilon = 0.01
        plus.flatten()[index] += epsilon
        minus.flatten()[index] -= epsilon
        with torch.no_grad():
            expected_loss = torch.nn.functional.cross_entropy(reference(activations), labels)
            slope = (
                torch.nn.functional.cross_entropy(reference(plus), labels)
                - torch.nn.functional.cross_entropy(reference(minus), labels)
            ) / (2 * epsilon)
        self.assertAlmostEqual(reply.data["loss"], expected_loss.item(), places=5)
        torch.testing.assert_close(gradients.flatten()[index], slope, atol=1e-4, rtol=0.05)

    def test_inference_matches_the_server_model_for_single_and_multi_item_batches(self):
        grad_modes = []

        def observe(_module, _inputs):
            grad_modes.append(torch.is_grad_enabled())

        for batch in (1, 2):
            with self.subTest(batch=batch):
                activations = self.activations(batch)
                reference = copy.deepcopy(server._state["unwrapped_model"]).eval()
                model = server._state["model"]
                model.train()
                with torch.no_grad():
                    expected = reference(activations)
                grad_modes.clear()
                with model.register_forward_pre_hook(observe):
                    reply = self.dispatch(self.inference_message(activations))
                self.assertEqual(grad_modes, [False])
                self.assertEqual(reply.type, server.MessageType.LOGITS)
                self.assertEqual(reply.data["tensor_shape"], [batch, 10])
                logits = server.deserialize_tensor(reply.raw["tensor"]).reshape(batch, 10)
                torch.testing.assert_close(logits, expected)
                self.assertFalse(server._state["model"].training)
                self.assertFalse(server._state["trained"])

    def test_inference_rejects_incompatible_shapes(self):
        for shape in (None, [], [1, 784], [1, 16, 8, 7], [1, 7, 7, 16]):
            data = {} if shape is None else {"tensor_shape": shape}
            with self.subTest(shape=shape), self.assertLogs(server._logger, level="ERROR"):
                self.assertIsNone(self.dispatch(self.message(server.MessageType.ACTIVATIONS, data)))

    def test_reset_replaces_learned_parameters_and_optimizer_state(self):
        self.dispatch(self.training_message())
        model, optimizer = server._state["model"], server._state["optimizer"]
        learned = {key: value.clone() for key, value in server._state["unwrapped_model"].state_dict().items()}
        self.assertTrue(optimizer.state)
        self.assertIsNone(self.dispatch(self.message(server.MessageType.RESET_SERVER)))
        self.assertIsNot(server._state["model"], model)
        self.assertIsNot(server._state["optimizer"], optimizer)
        self.assertTrue(
            any(
                not torch.equal(learned[key], value)
                for key, value in server._state["unwrapped_model"].state_dict().items()
            )
        )
        self.assertFalse(server._state["optimizer"].state)
        self.assertFalse(server._state["trained"])
        self.assertEqual(server._state["epoch_loss"], (0.0, 0))

    def test_empty_epoch_loss_is_finite_and_each_read_resets_the_window(self):
        self.assertEqual(server._take_epoch_loss(), 0)
        server._state["epoch_loss"] = (5.0, 2)
        self.assertEqual(server._take_epoch_loss(), 2.5)
        self.assertEqual(server._take_epoch_loss(), 0)

    def test_shutdown_without_training_keeps_storage_empty(self):
        server.on_shutdown()
        self.assertFalse(self.storage.objects)

    def test_missing_checkpoint_preserves_the_initialized_model(self):
        model = server._state["model"]
        before = {key: value.clone() for key, value in server._state["unwrapped_model"].state_dict().items()}
        server.on_connect(self.storage.agent_id)
        self.assertEqual(self.storage.requests, [(self.storage.agent_id, server.SERVER_WEIGHTS_KEY)])
        self.assertIs(server._state["model"], model)
        for key, value in server._state["unwrapped_model"].state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def checkpoint(self):
        self.dispatch(self.training_message())
        server.on_shutdown()
        return self.storage.objects[self.storage.agent_id, server.SERVER_WEIGHTS_KEY]

    def test_onnx_checkpoint_restores_the_trained_parameters_and_predictions(self):
        blob = self.checkpoint()
        proto = onnx.load_model_from_string(blob)
        onnx.checker.check_model(proto)
        self.assertEqual(proto.graph.input[0].type.tensor_type.shape.dim[0].dim_param, "batch")
        before = {key: value.clone() for key, value in server._state["unwrapped_model"].state_dict().items()}
        expected = self.dispatch(self.inference_message())
        torch.manual_seed(99)
        server.init(None, self.storage)
        self.assertTrue(
            any(
                not torch.equal(before[key], value)
                for key, value in server._state["unwrapped_model"].state_dict().items()
            )
        )
        server.on_connect(self.storage.agent_id)
        for key, value in server._state["unwrapped_model"].state_dict().items():
            torch.testing.assert_close(value, before[key])
        actual = self.dispatch(self.inference_message())
        self.assertEqual(actual.data, expected.data)
        torch.testing.assert_close(
            server.deserialize_tensor(actual.raw["tensor"]), server.deserialize_tensor(expected.raw["tensor"])
        )

    def test_incompatible_checkpoint_does_not_partially_load_weights(self):
        blob = self.checkpoint()
        proto = onnx.load_model_from_string(blob)
        proto.graph.initializer.pop()
        self.storage.objects[self.storage.agent_id, server.SERVER_WEIGHTS_KEY] = bytearray(proto.SerializeToString())
        server.init(None, self.storage)
        before = {key: value.clone() for key, value in server._state["unwrapped_model"].state_dict().items()}
        with self.assertLogs(server._logger, level="WARNING") as logs:
            server.on_connect(self.storage.agent_id)
        self.assertIn("do not fit the model", "\n".join(logs.output))
        for key, value in server._state["unwrapped_model"].state_dict().items():
            torch.testing.assert_close(value, before[key])


if __name__ == "__main__":
    unittest.main()
