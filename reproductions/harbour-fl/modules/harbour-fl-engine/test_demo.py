"""Check that each role can replay its evaluations to a newly opened dashboard."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from harbour_fl.runtime import VesselRuntime


class DemoHistoryTests(unittest.TestCase):
    def test_completed_status_replays_both_rounds_without_changing_the_first_snapshot(self):
        for role in ("client", "coordinator"):
            with self.subTest(role=role), patch.dict(os.environ, HARBOUR_FL_JOB_ID="demo"):
                runtime = VesselRuntime()
                sender = Mock()
                runtime.state.update(role=role, client_id="vessel_1", send=sender)
                publish = runtime._send_client_status if role == "client" else runtime._send_coordinator_status
                publish("ready")
                self.assertNotIn("results", json.loads(sender.text.call_args.args[0]))
                labels = ["passenger", "sailing"]
                for number in range(2):
                    runtime._record_demo_round(number, {"loss": 1 - number}, labels, [[1, 0], [1 - number, number]])
                    publish("waiting" if role == "client" else "round-completed", round=number)
                if role == "coordinator":
                    publish("run-completed")
                request = {"action": "status", "role": role, "client_id": "vessel_1", "job_id": "demo"}
                runtime._handle_status_request(request)
                history = json.loads(sender.text.call_args.args[0])["results"]
                self.assertEqual([entry["round"] for entry in history], [0, 1])
                self.assertEqual(history[1]["labels"], labels)
                self.assertEqual(history[1]["matrix"], [[1, 0], [0, 1]])
                self.assertEqual(json.loads(sender.text.call_args_list[1].args[0])["results"], history[:1])

    def test_rerun_requires_completed_demo_and_matching_job(self):
        import tempfile
        from pathlib import Path

        runtime = VesselRuntime()
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, HARBOUR_FL_JOB_ID="demo-1"):
            marker = Path(folder) / "restart"
            command = {"action": "run-again", "job_id": "demo-1"}
            with patch.dict(os.environ, HARBOUR_FL_DEMO_RESTART=str(marker)):
                runtime._handle_command(command)
                self.assertFalse(marker.exists())
                runtime.state["completed"] = True
                runtime._handle_command({**command, "job_id": "demo-2"})
                self.assertFalse(marker.exists())
                runtime._handle_command(command)
                runtime._handle_command(command)
                self.assertEqual(list(marker.parent.iterdir()), [marker])
