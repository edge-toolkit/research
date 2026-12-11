"""Command ownership, readiness and replay behavior without a Core SDK or network."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from harbour_fl.runtime import VesselRuntime
from harbour_fl.settings import COMMAND_TYPE, SCHEMA_VERSION


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"HARBOUR_FL_JOB_ID": "job", "HARBOUR_FL_READINESS_FILE": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.runtime = VesselRuntime()
        self.sender = Mock()
        self.runtime.state.update(role="coordinator", send=self.sender)

    def command(self, **fields):
        return {"type": COMMAND_TYPE, "schema_version": SCHEMA_VERSION, "job_id": "job", "action": "start", **fields}

    def replies(self):
        return [json.loads(call.args[0]) for call in self.sender.text.call_args_list]

    def test_start_is_idempotent_and_ignores_foreign_or_malformed_commands(self):
        for message in (
            self.command(job_id="other"),
            self.command(schema_version=999),
            self.command(action="unknown"),
            [],
            None,
            "not-json",
        ):
            with self.subTest(message=message):
                self.runtime.on_text_frame(json.dumps(message))
                self.assertFalse(self.runtime.state["start"].is_set())
        self.runtime.on_text_frame("{")
        self.sender.text.assert_not_called()
        self.runtime.on_text_frame(json.dumps(self.command()))
        self.runtime.on_text_frame(json.dumps(self.command()))
        self.assertTrue(self.runtime.state["start"].is_set())
        self.assertEqual([reply["status"] for reply in self.replies()], ["accepted", "already-started"])

    def test_status_replays_only_the_requested_role_and_client(self):
        self.runtime.state.update(role="client", client_id="vessel_2")
        self.runtime._send_client_status("training", round=3)
        cached = self.replies()[-1]
        self.sender.reset_mock()
        self.runtime.on_text_frame(json.dumps(self.command(action="status", client_id="vessel_1")))
        self.sender.text.assert_not_called()
        self.runtime.on_text_frame(json.dumps(self.command(action="status", client_id="vessel_2")))
        self.assertEqual(self.replies(), [cached])
        self.runtime.state["role"] = "coordinator"
        self.runtime._send_coordinator_status("waiting-for-clients", received_clients=["vessel_2"])
        cached = self.replies()[-1]
        self.sender.reset_mock()
        self.runtime.on_text_frame(json.dumps(self.command(action="status", role="client")))
        self.sender.text.assert_not_called()
        self.runtime.on_text_frame(json.dumps(self.command(action="status", role="coordinator")))
        self.assertEqual(self.replies(), [cached])

    def test_readiness_is_withdrawn_before_worker_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "ready"
            with patch.dict(os.environ, {"HARBOUR_FL_READINESS_FILE": str(marker)}):
                self.runtime._mark_ready()
                self.assertEqual(marker.read_text(), "ready\n")

                def check_at_failure(kind):
                    self.assertEqual(kind, "failed")
                    self.assertFalse(marker.exists())
                    self.assertFalse(self.runtime.state["application_ready"])
                    self.assertTrue(self.runtime.state["application_failed"])

                events = Mock()
                events.emit.side_effect = check_at_failure
                self.runtime.state["events"] = events
                with (
                    patch.object(self.runtime, "_coordinator_main", side_effect=RuntimeError("startup failed")),
                    self.assertLogs("harbour_fl", level="ERROR"),
                ):
                    self.runtime._worker_main()
                events.emit.assert_called_once_with("failed")

    def test_shutdown_unblocks_waiters_and_joins_workers(self):
        worker, probe = Mock(), Mock()
        self.runtime.state.update(worker=worker, network_check_thread=probe)
        with patch.dict(os.environ, {"HARBOUR_FL_PROBE_TIMEOUT_SECONDS": "2"}):
            self.runtime.on_shutdown()
        self.assertTrue(self.runtime.state["stop"].is_set())
        self.assertTrue(self.runtime.state["start"].is_set())
        self.assertIsNone(self.runtime.state["update_queue"].get_nowait())
        worker.join.assert_called_once_with(timeout=10.0)
        probe.join.assert_called_once_with(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
