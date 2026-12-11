"""Exercise the scaling command lifecycle without a Kubernetes cluster."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cli
import cluster
import common
import runner
from measurements import metric_interval


class ScalingCommands(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.settings = self.root / "study.json"
        self.config = common.load(common.ROOT / "settings.json")
        self.config["repetitions"] = 1
        common.save(self.settings, self.config)

    def launch(self, action, *args):
        argv = ["runner", action, "--settings", str(self.settings), "--output", str(self.root / "out"), *args]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as output:
            runner.main()
            return output.getvalue()

    def test_local_plan_and_status_include_interrupted_points(self):
        with patch.object(runner, "Cluster") as create:
            plan = json.loads(self.launch("plan"))
            self.assertEqual([j[1] for j in plan["jobs"]], self.config["clients"])
            folder = self.root / "out/c01-r01/attempt-01"
            folder.mkdir(parents=True)
            self.assertIn("interrupted; cleanup unverified", self.launch("status"))
            common.save(folder / "report.json", {"status": "failed", "cleanup_verified": True, "error": "timeout"})
            self.assertIn("failed cleanup=True timeout", self.launch("status"))
            create.assert_not_called()

    def test_smoke_gates_execution_and_receipts_survive_only_intact_retries(self):
        def execute(_cluster, settings, _snapshot, folder, _key, _count, _rep, **_kwargs):
            report = {"elapsed_seconds": 1, "cleanup_verified": True, "status": "passed", "rounds": settings["rounds"]}
            common.save(folder / "report.json", report)
            return report

        with (
            patch.object(runner, "ROOT", self.root),
            patch.object(runner, "Cluster") as factory,
            patch.object(runner, "preflight", return_value={"identity": "dataset"}),
            patch.object(runner, "prepare", return_value=({}, {})),
            patch.object(runner, "documents"),
            patch.object(runner, "curves"),
            patch("capacity.check_capacity"),
            patch.object(runner, "execute", side_effect=execute) as run,
        ):
            instance = factory.return_value
            instance.app = self.root
            instance.target.return_value = {"cluster_uid": "first"}
            with self.assertRaisesRegex(RuntimeError, "smoke first"):
                self.launch("run")
            self.launch("smoke")
            self.assertEqual(run.call_args.args[1]["rounds"], 1)
            self.launch("run", "--case", "3")
            self.assertEqual(run.call_args.args[5], 3)
            self.assertEqual(run.call_args.kwargs["target"], instance.target.return_value)
            self.assertIn("SKIP verified", self.launch("run", "--case", "3"))
            self.assertEqual(run.call_count, 2)
            report = self.root / "out/c03-r01/attempt-01/report.json"
            common.save(report, dict(common.load(report), rounds=77))
            self.launch("run", "--case", "3")
            self.assertEqual(run.call_args.args[3].name, "attempt-02")
            self.assertEqual(run.call_count, 3)
            instance.target.return_value = {"cluster_uid": "replacement"}
            with self.assertRaisesRegex(RuntimeError, "Inputs changed"):
                self.launch("run", "--case", "3")
            self.assertEqual(run.call_count, 3)

    def test_startup_waits_for_current_generation_then_loaded_data(self):
        k = Mock()
        k.get.side_effect = [
            {"metadata": {"generation": 2}, "status": {"observedGeneration": i, "availableReplicas": 1}} for i in (1, 2)
        ]
        k.logs.side_effect = ["loading", "3 validation pairs", "worker initialization failed"]
        with patch.object(runner.time, "sleep") as sleep:
            runner.wait_rollouts(k, ["client"])
            runner.wait_clients(k, ["client"])
            self.assertEqual(sleep.call_count, 2)
            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                runner.wait_clients(k, ["client"])
            for wait in (runner.wait_clients, runner.wait_rollouts):
                with self.assertRaises(TimeoutError):
                    wait(k, ["client"], timeout=0)

    def test_launch_uses_absolute_paths_and_selected_python(self):
        for args in [["--output"], ["--settings="]]:
            with self.assertRaises(ValueError):
                cli.arguments(args)
        with (
            patch.object(sys, "argv", ["cli", "check", "--settings=" + str(self.settings), "--output", "folder"]),
            patch.object(cluster, "locate", return_value=self.root),
            patch("shutil.which", return_value=sys.executable),
            patch("os.execv") as execute,
        ):
            cli.main()
            command = execute.call_args.args[1]
            self.assertIn(str(self.root / ".venv/bin/python"), command)
            self.assertEqual(command[-1], str(Path("folder").resolve()))
            self.assertIn("--settings=" + str(self.settings.resolve()), command)

    def test_locks_are_exclusive_and_released_on_exit(self):
        with patch.object(runner, "ROOT", self.root):
            k = Mock(app=self.root)
            with runner.locks(k), self.assertRaisesRegex(RuntimeError, "Another benchmark"), runner.locks(k):
                self.fail("duplicate study acquired the same lock")
            with runner.locks(k):
                self.assertTrue((self.root / "active.lock").exists())

    def test_target_and_inventory_use_explicit_context_and_namespace(self):
        settings = dict(self.config, context="chosen", kubeconfig="config")
        with (
            patch.object(cluster, "application", return_value=self.root),
            patch.object(cluster, "adapter", return_value=(None, None)),
        ):
            k = cluster.Cluster(settings)
            with self.assertRaisesRegex(ValueError, "own"):
                cluster.Cluster(dict(settings, namespace=settings["source_namespace"]))
        config = {
            "contexts": [{"name": "chosen", "context": {"cluster": "one"}}],
            "clusters": [{"name": "one", "cluster": {"server": "https://test.invalid"}}],
        }
        with patch.object(
            cluster,
            "command",
            side_effect=[json.dumps(config), '{"metadata":{"uid":"abc"}}', '{"items":[]}', "logs", "source"],
        ) as command:
            self.assertEqual(
                k.target(), {"server": "https://test.invalid", "cluster_uid": "abc", "namespace": k.namespace}
            )
            self.assertEqual(k.resources(), {"items": []})
            self.assertEqual(k.logs("client", pod="client-abc"), "logs")
            self.assertEqual(k.call("get", "pods", source=True), "source")
            for call in command.call_args_list:
                self.assertEqual(call.args[0][:5], ["kubectl", "--kubeconfig", "config", "--context", "chosen"])
            self.assertIn("pod/client-abc", command.call_args_list[-2].args[0])
            self.assertIn(settings["source_namespace"], command.call_args.args[0])
            for doc in [{"kind": "Namespace", "metadata": {"name": "other"}}, {"kind": "Pod", "metadata": {}}]:
                with self.assertRaisesRegex(ValueError, "Refusing"):
                    k.apply([doc])
            with self.assertRaisesRegex(RuntimeError, "ownership journal"):
                k.apply([])
            self.assertEqual(command.call_count, 5)

    def test_bad_windows_and_failed_writes_do_not_replace_evidence(self):
        for window in ("1d", "0s", "-10s"):
            with self.assertRaisesRegex(ValueError, "window"):
                metric_interval({"window": window, "timestamp": "2026-01-01T00:00:00Z"})
        with self.assertRaises(ValueError):
            common.save(self.settings, {"metric": float("nan")})
        self.assertEqual(list(self.root.iterdir()), [self.settings])
        self.assertEqual(common.load(self.settings), self.config)

    def test_cli_validates_settings_before_accessing_a_cluster(self):
        for settings in [{"rounds": 0}, {"torch_threads": 2}, {"study_design": "other"}]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                runner.validate({**self.config, **settings})
        with patch.object(sys, "argv", ["cli", "smoke", "--case", "6"]), self.assertRaisesRegex(ValueError, "only"):
            cli.main()
        with (
            patch.object(sys, "argv", ["cli", "status"]),
            patch.object(os, "execv", side_effect=SystemExit) as execute,
            self.assertRaises(SystemExit),
        ):
            cli.main()
        self.assertEqual(execute.call_args.args[0], sys.executable)
        self.assertEqual(execute.call_args.args[1][-1], "status")

    def test_snapshot_rejects_escaping_symlinks_and_repairs_incomplete_files(self):
        import dataset_snapshot

        source = self.root / "features"
        source.mkdir()
        dest = self.root / "snapshot"
        (source / "escaped").symlink_to(self.settings)
        for name in ["../study.json", "/absolute", "escaped"]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "relative|escapes"):
                dataset_snapshot.copy_verified(source, dest, {name: "unknown"})
        (source / "sample").write_bytes(b"expected")
        (dest / "sample").write_bytes(b"incomplete")
        hashes = {"sample": common.sha(source / "sample")}
        dataset_snapshot.copy_verified(source, dest, hashes)
        self.addCleanup(dest.chmod, 0o755)
        self.assertEqual((dest / "sample").read_bytes(), b"expected")
        (source / "sample").write_bytes(b"changed")
        dataset_snapshot.copy_verified(source, dest, hashes)
        self.assertEqual((dest / "sample").read_bytes(), b"expected")

    def test_command_preserves_failure_details_and_success_stdout(self):
        self.assertEqual(common.command([sys.executable, "-c", "print(input().upper())"], stdin="value\n"), "VALUE\n")
        with self.assertRaises(common.CommandError) as error:
            common.command([sys.executable, "-c", "import sys; print('failure', file=sys.stderr); sys.exit(7)"])
        self.assertEqual(error.exception.returncode, 7)
        self.assertEqual(error.exception.stderr.strip(), "failure")

    def test_duplicate_and_divergent_round_evidence_is_rejected(self):
        import measurements
        import partitions

        record = "coordinator completed round 0: {'accuracy': 0.75}\n"
        with self.assertRaisesRegex(ValueError, "Duplicate round"):
            measurements.parse_rounds({"vessel-coordinator": record * 2})
        adapter = Mock()
        adapter.parse_logs.return_value = {"rounds": [], "client_rounds": {}}
        with self.assertRaisesRegex(ValueError, "disagree"):
            measurements.parse_rounds({"vessel-coordinator": record}, adapter, 1)
        with self.assertRaisesRegex(ValueError, "Not enough"):
            partitions.balance([], 3, 12)
        header = "segment_id,standard_label,feature_path\n"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            partitions.union([header + "1,a,one.npz\n", header + "1,b,two.npz\n"])

    def test_cleanup_rejects_a_replacement_while_waiting_for_deletion(self):
        k = cluster.Cluster.__new__(cluster.Cluster)
        k.namespace = "et-benchmark-scaling"
        k.namespace_owner = {"token": "ours", "uid": "original"}
        original = {
            "labels": {cluster.LABEL: cluster.OWNER, cluster.ATTEMPT_LABEL: "ours"},
            "uid": "original",
            "resourceVersion": "10",
        }
        k.call = Mock(
            side_effect=[json.dumps({"metadata": original}), "", json.dumps({"metadata": dict(original, uid="new")})]
        )
        with self.assertRaisesRegex(RuntimeError, "replaced"):
            k.cleanup()
        self.assertEqual(sum(c.args[0] == "delete" for c in k.call.call_args_list), 1)
        k.call = Mock(return_value='{"metadata":{"uid":"unrelated"}}')
        with self.assertRaisesRegex(RuntimeError, "ownership label"):
            k.cleanup()
        self.assertEqual(k.call.call_count, 1)
