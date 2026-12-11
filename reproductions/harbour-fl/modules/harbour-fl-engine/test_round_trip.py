"""Exercise client training and coordinator admission using in-memory checkpoint storage."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from harbour_fl import service_checks
from harbour_fl.checkpoints import _checkpoint_bytes, _load_checkpoint
from harbour_fl.learning import _new_model
from harbour_fl.runtime import VesselRuntime
from harbour_fl.settings import ROUND_TYPE, UPDATE_TYPE
from test_fixtures import prepared


class RoundTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        prepared(Path(temp.name))
        self.enterContext(
            patch.dict(
                os.environ,
                HARBOUR_FL_JOB_ID="trial",
                HARBOUR_FL_DATA_ROOT=temp.name,
                HARBOUR_FL_DEVICE="cpu",
                HARBOUR_FL_READINESS_FILE="",
                HARBOUR_FL_INVALID_UPDATE="false",
                ET_BENCHMARK_GPU_FAULTS="0",
                HARBOUR_FL_ROUND_TIMEOUT_SECONDS="2",
            )
        )
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.model = _new_model(torch, 2)
        self.payload = _checkpoint_bytes(self.model, ["a", "b"], 0, torch)
        self.storage = {("hub", "global.pt"): self.payload}
        self.coordinator = self.runtime("coordinator", "hub")
        self.client = self.runtime("client", "local")
        self.round = {
            "type": ROUND_TYPE,
            "schema_version": 1,
            "round": 0,
            "job_id": "trial",
            "coordinator_id": "hub",
            "filename": "global.pt",
        }

    def runtime(self, role, agent):
        runtime = VesselRuntime()
        storage = Mock()
        storage.get.side_effect = lambda owner, name: self.storage.get((owner, name))
        storage.put.side_effect = lambda name, content: self.storage.update({(agent, name): content})
        runtime.state.update(role=role, client_id="vessel_1", agent_id=agent, storage=storage, send=Mock())
        return runtime

    def train(self):
        self.client.on_text_frame(json.dumps(self.round))
        self.client.state["update_queue"].put(None)
        self.client._client_main()
        messages = [json.loads(c.args[0]) for c in self.client.state["send"].text.call_args_list]
        self.assertEqual(
            [m["status"] for m in messages], ["dataset-loaded", "training", "uploading-update", "ready", "waiting"]
        )
        return messages[-2]

    def test_local_training_upload_and_acceptance(self):
        message = self.train()
        self.assertEqual(message["type"], UPDATE_TYPE)
        self.assertEqual(message["samples"], 2)
        self.assertEqual(message, self.client.state["responses"][0])
        self.assertEqual(message["metrics"]["global_checkpoint_bytes"], len(self.payload))
        self.assertEqual(message["metrics"]["update_bytes"], len(self.storage["local", message["filename"]]))
        self.coordinator.on_text_frame(json.dumps(message))
        (update,) = self.coordinator._collect_round("trial", 0, "global.pt", ("vessel_1",))
        state = update["checkpoint"]["state_dict"]
        self.assertTrue(any(not torch.equal(t, state[k]) for k, t in self.model.state_dict().items()))
        self.assertTrue(all(torch.isfinite(t).all() for t in state.values()))

    def test_fault_injection_replaces_uploaded_tensors_and_coordinator_rejects_them(self):
        with patch.dict(os.environ, HARBOUR_FL_INVALID_UPDATE="true"):
            message = self.train()
        self.assertEqual(self.client.state["storage"].put.call_count, 2)
        self.reject(message, "nonfinite")

    def reject(self, message, reason):
        self.coordinator._event = Mock()
        self.coordinator.on_text_frame(json.dumps(message))
        self.coordinator.state["update_queue"].put(None)
        with self.assertRaisesRegex(RuntimeError, "coordinator stopped"):
            self.coordinator._collect_round("trial", 0, "global.pt", ("vessel_1",))
        event = self.coordinator._event.call_args
        self.assertEqual(event.args, ("update-rejected",))
        self.assertIn(reason, event.kwargs["reason"])

    def test_invalid_contributions_cannot_satisfy_quorum(self):
        for model, labels, extra, samples, reason in [
            (self.model, ["a", "b"], {}, True, "sample count"),
            (self.model, ["b", "a"], {}, 2, "labels"),
            (self.model, ["a", "b"], {"image_preprocessing": {"enabled": True}}, 2, "preprocessing"),
            (torch.nn.Linear(2, 2), ["a", "b"], {}, 2, "parameters"),
            (_new_model(torch, 2), ["a", "b"], {}, 2, "norm bound"),
        ]:
            with self.subTest(reason=reason), patch.dict(os.environ, HARBOUR_FL_MAX_UPDATE_NORM="0.00001"):
                self.storage["local", "update"] = _checkpoint_bytes(model, labels, 0, torch, **extra)
                self.reject(
                    {
                        "type": UPDATE_TYPE,
                        "schema_version": 1,
                        "job_id": "trial",
                        "round": 0,
                        "status": "ready",
                        "client_id": "vessel_1",
                        "bucket": "local",
                        "filename": "update",
                        "samples": samples,
                    },
                    reason,
                )

    def test_invalid_round_does_not_publish_a_checkpoint(self):
        for fields, error, reason in [
            ({"job_id": "foreign"}, ValueError, "unexpected FL job"),
            ({"filename": None}, TypeError, "checkpoint pointer"),
            ({"round": 1}, ValueError, "metadata"),
        ]:
            with self.subTest(fields=fields), self.assertRaisesRegex(error, reason):
                self.client._run_client_round({**self.round, **fields}, [], [], ["a", "b"], torch)
        self.client.state["storage"].put.assert_not_called()

    def test_checkpoint_save_delay_is_bounded_before_commit(self):
        store = Mock()
        with (
            patch.dict(os.environ, HARBOUR_FL_CHECKPOINT_WRITE_DELAY_SECONDS="31"),
            self.assertRaisesRegex(ValueError, "delay"),
        ):
            self.coordinator._save_recovery_checkpoint(store, b"data", 2)
        store.save.assert_not_called()
        with patch.dict(os.environ, HARBOUR_FL_CHECKPOINT_WRITE_DELAY_SECONDS="2"), patch("time.sleep") as sleep:
            self.coordinator._save_recovery_checkpoint(store, b"data", 2)
        sleep.assert_called_once_with(2)
        store.save.assert_called_once_with(b"data", 2)

    def test_completed_checkpoint_restores_history_without_retraining(self):
        events = Mock(instance="original")
        self.coordinator.state.update(events=events)
        store = events.checkpoints.return_value
        store.load.return_value = None
        message = self.train()
        payload = self.storage["local", message["filename"]]
        self.coordinator._collect_round = Mock(
            return_value=[{**message, "checkpoint": _load_checkpoint(payload, torch)}]
        )
        with patch.dict(
            os.environ,
            HARBOUR_FL_CLIENTS="vessel_1",
            HARBOUR_FL_ROUNDS="1",
            HARBOUR_FL_AUTO_START="1",
            HARBOUR_FL_START_DELAY_SECONDS="0",
            HARBOUR_FL_RESUME="true",
        ):
            self.coordinator._coordinator_main()
            self.assertTrue(self.coordinator.state["completed"])
            payload, progress = store.save.call_args.args
            self.assertEqual(progress, 1)
            store.load.return_value = (payload, progress)
            restored = self.runtime("coordinator", "hub")
            restored.state["events"] = events
            restored._collect_round = Mock()
            restored._coordinator_main()
            self.assertTrue(restored.state["completed"])
            restored._collect_round.assert_not_called()
            self.assertEqual(store.save.call_count, 2)
            self.assertIn("resume-completed", [c.args[0] for c in events.emit.call_args_list])


class ProbeLoopTests(unittest.TestCase):
    def test_reconnects_after_each_failure_and_closes_last_socket(self):
        runtime = VesselRuntime()
        sockets = [Mock() for _ in range(3)]
        events = []

        def record(kind, **fields):
            events.append((kind, fields))
            if len(events) >= 3:
                runtime.state["stop"].set()

        runtime._event = record
        runtime.state.update(role="client")
        with (
            patch.dict(os.environ, HARBOUR_FL_PROBE_INTERVAL_SECONDS="0"),
            patch("websocket.create_connection", side_effect=sockets) as connect,
            patch.object(service_checks, "rtt_once", side_effect=[TimeoutError(), ConnectionError(), 3.5]),
        ):
            service_checks.start_network_checks(runtime)
            thread = runtime.state["network_check_thread"]
            try:
                service_checks.start_network_checks(runtime)
                self.assertIs(thread, runtime.state["network_check_thread"])
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
            finally:
                runtime.state["stop"].set()
                thread.join(timeout=2)
        self.assertEqual(connect.call_count, 3)
        for peer in sockets:
            peer.close.assert_called_once_with(timeout=0)
        self.assertEqual(
            [(f["sequence"], f["status"]) for _, f in events], [(1, "timeout"), (2, "failure"), (3, "success")]
        )
        self.assertEqual(events[-1][1]["rtt_ms"], 3.5)


class RuntimeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                HARBOUR_FL_ROLE="client",
                HARBOUR_FL_CLIENT_ID="vessel_1",
                HARBOUR_FL_JOB_ID="job",
                HARBOUR_FL_READINESS_FILE="",
                HARBOUR_FL_PROBES_ENABLED="1",
                HARBOUR_FL_PROBE_OBSERVER_ID="observer",
            )
        )
        self.runtime = VesselRuntime()
        self.send = Mock()
        self.runtime.init(self.send, Mock())

    def test_entrypoint_validates_role_before_connecting(self):
        import runpy

        entry = runpy.run_path(str(Path(__file__).parent / "pkg/et_ws_pyo3_harbour_fl_demo.py"))
        for env, reason in [({"HARBOUR_FL_ROLE": "hub"}, "ROLE"), ({"HARBOUR_FL_CLIENT_ID": "unknown"}, "CLIENT_ID")]:
            with patch.dict(os.environ, env), self.assertRaisesRegex(RuntimeError, reason):
                entry["init"](self.send, Mock())
        with patch.dict(os.environ, RECOVERY_JOB_ID="different"), self.assertRaisesRegex(RuntimeError, "must match"):
            self.runtime.on_connect("agent")
        self.assertIsNone(self.runtime.state["worker"])

    def test_probe_acknowledgement_is_scoped_to_recognised_messages(self):
        envelope = {"type": "et-agent-message", "message_id": "m", "message": {"type": "unrelated"}}
        self.runtime.on_text_frame(json.dumps(envelope))
        self.send.text.assert_not_called()
        envelope["message"] = {"type": service_checks.TASK, "schema_version": 1, "job_id": "job", "probe_id": "bad"}
        self.runtime.on_text_frame(json.dumps(envelope))
        self.assertEqual(json.loads(self.send.text.call_args.args[0]), {"type": "et-message-ack", "message_id": "m"})
        self.assertTrue(self.runtime.state["update_queue"].empty())
        with patch.object(service_checks, "start_network_checks") as start:
            self.runtime._mark_ready()
            start.assert_called_once_with(self.runtime)

    def test_reconnect_does_not_duplicate_or_revive_failed_workers(self):
        worker = Mock()
        worker.is_alive.return_value = True
        events = Mock()
        self.runtime.state.update(worker=worker, events=events)
        self.runtime.on_connect("new")
        events.emit.assert_called_once_with("reconnected")
        self.runtime.state["gpu_failed"] = True
        self.runtime.on_connect("again")
        message = {"type": ROUND_TYPE, "round": 2, "schema_version": 1, "job_id": "job"}
        self.runtime.on_text_frame(json.dumps(message))
        self.assertTrue(self.runtime.state["update_queue"].empty())
        self.assertIs(self.runtime.state["worker"], worker)
        self.assertEqual(events.emit.call_count, 1)

    def test_invalid_rounds_and_cross_job_replays_do_not_generate_updates(self):
        msg = {"type": ROUND_TYPE, "schema_version": 1, "job_id": "job"}
        for number in (-1, "0", None, True, False, 0.0):
            self.runtime.on_text_frame(json.dumps(dict(msg, round=number)))
        self.assertTrue(self.runtime.state["update_queue"].empty())
        self.assertFalse(self.runtime.state["seen_rounds"])
        self.runtime.on_text_frame(json.dumps(dict(msg, round=0)))
        self.runtime.on_text_frame(json.dumps(dict(msg, round=0)))
        self.runtime.state["responses"][0] = {"job_id": "job"}
        self.runtime.on_text_frame(json.dumps(dict(msg, round=0, job_id="foreign")))
        self.assertEqual(self.runtime.state["update_queue"].qsize(), 1)
        self.send.text.assert_not_called()

    def test_coordinator_rejects_incomplete_or_failed_rounds(self):
        self.runtime.state.update(role="coordinator", agent_id="coord")
        queue = self.runtime.state["update_queue"]
        base = {"type": UPDATE_TYPE, "job_id": "job", "round": 0, "client_id": "vessel_1"}
        queue.put(dict(base, round=99))
        queue.put(dict(base, round=False, status="failed", error="invalid round"))
        queue.put(dict(base, status="failed", error="bad input"))
        with self.assertRaisesRegex(RuntimeError, "bad input"):
            self.runtime._collect_round("job", 0, "initial", ("vessel_1",))
        self.runtime.state["storage"].get.assert_not_called()
        with (
            patch.dict(os.environ, HARBOUR_FL_ROUND_TIMEOUT_SECONDS="0"),
            self.assertRaisesRegex(TimeoutError, "vessel_1"),
        ):
            self.runtime._collect_round("job", 0, "initial", ("vessel_1",))

    def test_sample_weighted_aggregation_preserves_integer_buffers(self):
        from harbour_fl.learning import _fed_avg

        model = torch.nn.BatchNorm1d(2)
        updates = []
        for value, count in [(2, 1), (6, 3)]:
            state = {k: torch.full_like(t, value) for k, t in model.state_dict().items()}
            updates.append({"samples": count, "checkpoint": {"state_dict": state}})
        _fed_avg(model, updates, torch)
        torch.testing.assert_close(model.weight, torch.tensor([5.0, 5.0]))
        self.assertEqual(model.num_batches_tracked.item(), 2)
        with self.assertRaisesRegex(ValueError, "no samples"):
            _fed_avg(model, [], torch)
