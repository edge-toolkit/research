"""Exercise scheduling decisions with recorded-style kubectl responses, without deploying workloads."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from test_controller import node

from experiments.scheduling import controller as ctl
from experiments.scheduling.placement import KubernetesRuntime, OrchestrationError


class SchedulingTests(unittest.TestCase):
    def test_log_polling_counts_distinct_rounds_and_respects_deadline(self):
        runtime = KubernetesRuntime("test", "ns")
        adapter = ctl.HarbourFLAdapter(runtime)
        line = "coordinator completed round 1:\n"
        with (
            patch(
                "subprocess.run",
                side_effect=[
                    Mock(returncode=0, stdout=line * 2),
                    Mock(returncode=0, stdout=line + "coordinator completed round 2:"),
                ],
            ) as run,
            patch.object(ctl.time, "sleep") as sleep,
        ):
            self.assertEqual(ctl.wait_for_round(adapter, "start", 2, ctl.time.monotonic() + 30, ctl.now()), 2)
            sleep.assert_called_once_with(2)
            self.assertIn("--since-time=start", run.call_args.args[0])
            with self.assertRaisesRegex(OrchestrationError, "timed out"):
                ctl.wait_for_round(adapter, "start", 2, 0, ctl.now())

    def test_baseline_relocation_and_no_target_policies(self):
        for mode, available, status in [
            ("baseline", False, "passed"),
            ("relocate", False, "skipped"),
            ("expect-no-target", False, "passed"),
            ("relocate", True, "passed"),
        ]:
            with (
                self.subTest(mode=mode, available=available),
                tempfile.TemporaryDirectory() as directory,
                patch.object(ctl, "KubernetesRuntime") as factory,
                patch.object(ctl, "wait_for_round", return_value=3),
            ):
                runtime = factory.return_value
                runtime.workload.return_value = ctl.WorkloadState("vessel-2", "before", "a", True, 0)
                runtime.nodes.return_value = [node("a"), node("b", ready=available)]
                runtime.relocate.return_value = ctl.WorkloadState("vessel-2", "after", "b", True, 0)
                report = ctl.execute({"action_mode": mode}, Path(directory), False)
                self.assertEqual(report["status"], status)
                runtime.restart.assert_not_called()
                if available:
                    runtime.relocate.assert_called_once_with("vessel-2", "b", 180)
                    runtime.restore_placement.assert_called_once()
                    self.assertEqual(report["decision"]["target_node"], "b")
                else:
                    runtime.relocate.assert_not_called()
                    runtime.restore_placement.assert_not_called()
                if mode == "expect-no-target":
                    self.assertTrue(report["expected_rejection_observed"])
                elif mode == "baseline":
                    runtime.nodes.assert_not_called()
                    self.assertIsNone(report["decision"])

    def test_plan_is_read_only_and_execution_reports_failures(self):
        with patch.object(ctl, "execute") as execute, redirect_stdout(io.StringIO()) as output:
            with patch.object(sys, "argv", ["controller", "--show-plan"]):
                self.assertEqual(ctl.main(), 0)
                self.assertIn("workload_id", json.loads(output.getvalue()))
                execute.assert_not_called()
            with patch.object(sys, "argv", ["controller", "--keep-placement"]):
                execute.return_value = {"status": "passed", "job_id": "job"}
                self.assertEqual(ctl.main(), 0)
                self.assertTrue(execute.call_args.args[-1])
                execute.side_effect = OrchestrationError("offline")
                self.assertEqual(ctl.main(), 1)
                self.assertIn("offline", output.getvalue())
        for invalid in [{"rounds": 1}, {"action_mode": "unknown"}]:
            with self.assertRaises(OrchestrationError):
                ctl.validate_policy(invalid)

    def test_rollout_checks_latest_active_pod_and_scopes_commands(self):
        runtime = KubernetesRuntime("ctx", "ns")
        pods = [
            {
                "metadata": {"creationTimestamp": str(i), "name": f"pod-{i}"},
                "spec": {"nodeName": "b"},
                "status": {"containerStatuses": [{"ready": True, "restartCount": i}]},
            }
            for i in range(3)
        ]
        pods[-1]["metadata"]["deletionTimestamp"] = "now"
        commands = []

        def kubectl(argv, **_kwargs):
            commands.append(argv)
            value = (
                {"items": pods}
                if "pods" in argv
                else {"spec": {"template": {"spec": {"nodeSelector": {"pool": "cpu"}}}}}
            )
            return subprocess.CompletedProcess(argv, 0, json.dumps(value))

        with patch("subprocess.run", side_effect=kubectl):
            self.assertEqual(runtime.placement("app"), {"pool": "cpu"})
            runtime.scale("app", 1)
            runtime.set_env("app", ["X=1"])
            runtime.wait_rollout("app", 5)
            state = runtime.relocate("app", "b", 5)
            self.assertEqual((state.pod_name, state.restart_count), ("pod-1", 1))
            self.assertEqual(
                json.loads(next(cmd[-1] for cmd in commands if "patch" in cmd))["spec"]["template"]["spec"][
                    "nodeSelector"
                ],
                {"kubernetes.io/hostname": "b"},
            )
            pods[1]["status"]["containerStatuses"][0]["ready"] = False
            with self.assertRaisesRegex(OrchestrationError, "not ready"):
                runtime.restart("app", 5)
            pods.clear()
            with self.assertRaisesRegex(OrchestrationError, "no active"):
                runtime.workload("app")
            for argv in commands:
                self.assertEqual(argv[:3], ("kubectl", "--context", "ctx"))
                self.assertEqual(argv[argv.index("-n") + 1], "ns")
        with (
            patch("subprocess.run", return_value=Mock(returncode=1, stderr="denied")),
            self.assertRaisesRegex(OrchestrationError, "denied"),
        ):
            runtime.scale("app", 0)

    def test_scenario_listing_and_bad_arguments_never_launch_a_run(self):
        from experiments.scheduling import benchmark

        for args, code in [(["--list"], 0), (["unknown"], 2), (["--all", "--repeat", "0"], 2)]:
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["benchmark", *args]),
                redirect_stdout(io.StringIO()) as out,
                patch.object(ctl, "execute") as launch,
            ):
                self.assertEqual(benchmark.main(), code)
                if code == 0:
                    self.assertTrue(out.getvalue().strip())
                launch.assert_not_called()
        for value in ("123m", "123000u", "123000000n"):
            self.assertEqual(ctl.parse_cpu(value), 123)
