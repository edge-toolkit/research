"""Verify benchmark CLI, release staging and scenario translation without a cluster."""

import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import adapter
import configure_deployment
import integration
import study_support
from deployment_support import release
from et_experiments.utils import BenchmarkError, utc_now

ROOT = Path(__file__).resolve().parents[1]


class EntryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_browser_run_persists_repetition_seed_and_forwards_options(self):
        request = self.root / "request.json"
        with (
            patch.dict(os.environ, BENCHMARK_REQUEST_FILE=str(request), BENCHMARK_OUTPUT_DIR=str(self.root)),
            patch.object(os, "execv") as launch,
        ):
            for paired in (True, False):
                request.write_text(
                    json.dumps(
                        {
                            "scenario": "baseline",
                            "repetition": 4,
                            "parameters": {
                                "seed": 41,
                                "rounds": 7,
                                "sample_interval_seconds": 1.5,
                                "paired_baseline": paired,
                            },
                        }
                    )
                )
                self.assertEqual(adapter.main(), 127)
                executable, args = launch.call_args.args
                self.assertEqual(executable, sys.executable)
                self.assertEqual(args[2], "baseline")
                self.assertEqual("--paired-baseline" in args, paired)
                self.assertEqual(args[args.index("--sample-interval") + 1], "1.5")
                scenario = json.loads(Path(args[args.index("--scenarios") + 1]).read_text())["baseline"]
                self.assertEqual((scenario["seed"], scenario["rounds"]), (44, 7))

    def test_benchmark_exit_codes(self):
        for result, code in [(0, 0), (BenchmarkError("offline"), 2)]:
            with (
                patch("et_experiments.benchmarking.cli.main", side_effect=[result]) as cli,
                self.assertRaises(SystemExit) as exit_,
            ):
                runpy.run_path(str(ROOT / "benchmarking/benchmark.py"), run_name="__main__")
            self.assertEqual(exit_.exception.code, code)
            self.assertIsInstance(cli.call_args.args[0].application, integration.HarbourFLAdapter)

    def test_staging_replaces_stale_wheels_and_copies_matching_modules(self):
        source = self.root / "release"
        cache = self.root / ".local-core-python"
        cache.mkdir()
        stale = cache / "outdated.whl"
        stale.touch()
        for name in ("bin/et-cli", "images/core-runtime.tar", "python/edge_toolkit-new.whl", "python/et_ws-new.whl"):
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"release")
        for name in ("pyo3-mlflow", "server-static", "wasm-agent"):
            folder = source / "modules/@edge-toolkit" / ("et-ws-" + name)
            folder.mkdir(parents=True)
            (folder / "package.json").write_text(name)
        with (
            patch.object(release, "PROJECT_ROOT", self.root),
            patch.object(sys, "argv", ["configure", "core-release", str(source)]),
        ):
            self.assertEqual(configure_deployment.main(), 0)
        self.assertFalse(stale.exists())
        self.assertEqual(sorted(p.name for p in cache.iterdir()), ["edge_toolkit-new.whl", "et_ws-new.whl"])
        for folder, name in [
            ("pyo3-mlflow", "pyo3-mlflow"),
            ("static", "server-static"),
            ("ws-wasm-agent", "wasm-agent"),
        ]:
            self.assertEqual((self.root / ".local-modules" / folder / "pkg/package.json").read_text(), name)

    def test_deployment_commands_forward_the_selected_path(self):
        for action, func in [
            ("k3s", "configure_k3s"),
            ("mise", "configure_mise"),
            ("scenario", "configure_scenario"),
            ("credentials", "retain_credentials"),
        ]:
            with (
                patch.object(configure_deployment, func) as configure,
                patch.object(sys, "argv", ["configure", action, str(self.root)]),
            ):
                self.assertEqual(configure_deployment.main(), 0)
                configure.assert_called_once_with(self.root)

    def test_portable_study_resolves_application_controller_and_dedicated_context(self):
        with self.assertRaisesRegex(RuntimeError, "prepared"):
            study_support.application({}, self.root / "benchmarking/scaling")
        with self.assertRaisesRegex(RuntimeError, "controller is missing"):
            study_support.controller_source(self.root)
        for name in ("src/harbour_fl/workload.py", "benchmarking/integration.py", ".venv/bin/python", "recovery.json"):
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        self.assertEqual(study_support.application({}, self.root / "benchmarking/scaling"), self.root.resolve())
        original = study_support.source_identity(self.root)
        (self.root / "recovery.json").write_text("{}")
        self.assertNotEqual(study_support.source_identity(self.root), original)
        with patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ):
            module, instance = study_support.adapter(
                ROOT, ROOT / "benchmarking/scaling", {"context": "test", "namespace": "isolated"}, workers=["vessel-1"]
            )
            self.assertEqual(module.NAMESPACE, "isolated")
            self.assertEqual(instance.config.context, "test")
            self.assertEqual(instance.config.workers, ("vessel-1",))
            self.assertEqual(instance.config.namespace, "isolated")


class FaultScopeTests(unittest.TestCase):
    def test_only_the_target_receives_the_fault(self):
        app = integration.HarbourFLAdapter()
        for kind, opts, flag in [
            ("dataset_read_latency", {"delay_ms": 10}, "IO_READ_DELAY_MS=10"),
            ("image_noise", {"noise_std": 0.1}, "IMAGE_NOISE_STD=0.1"),
            ("audio_noise", {"snr_db": 10}, "AUDIO_SNR_DB=10"),
            ("missing_modality", {"modality": "audio"}, "MISSING_MODALITY=audio"),
            ("invalid_update", {}, "INVALID_UPDATE=true"),
        ]:
            fault = dict(type=kind, target="vessel-2", **opts)
            backend = Mock()
            with self.subTest(kind=kind), patch("integration.time.sleep"):
                self.assertEqual(app.application_fault(fault)["status"], "configured")
                app.configure_run(backend, Mock(), "trial", {"rounds": 3, "fault": fault}, utc_now())
                targets = [c.args[2] for c in backend.kubectl.call_args_list if "HARBOUR_FL_" + flag in c.args]
                self.assertEqual(targets, ["deployment/vessel-2"])

    def test_rejects_unknown_devices_and_unprepared_conditions(self):
        for scenario in [{"device": "fake"}, {"client_devices": {"other": "cpu"}}]:
            with self.assertRaises(BenchmarkError):
                integration.validate_compute(scenario)
        for fault in [{"type": "missing_modality", "modality": "other"}, {"type": "image_noise", "noise_std": 0.15}]:
            with self.assertRaises(BenchmarkError):
                integration.application_fault(dict(fault, target="vessel-1"))

    def test_reference_binds_observed_preprocessing_and_marks_incomplete_evidence(self):
        app = integration.HarbourFLAdapter()
        event = {
            "kind": "image-preprocessing",
            "participant": "vessel_1",
            "workload": "vessel-1",
            "settings": {"enabled": False},
        }
        report = {
            "reference": {"conditions": {}},
            "effective_scenario": {"model_profile": "pretrained"},
            "diagnostic_events": [event, event.copy()],
            "status": "passed",
            "workload": app.observe({}, None, 1, utc_now()),
            "events": [],
            "fault": {"type": "none"},
            "resilience": {"completion_ratio": 0, "completed_units_per_minute": 0},
        }
        app.enrich_report(report)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(event["participant_workload"], "vessel-1")
        ref = report["reference"]
        self.assertEqual(ref["conditions"]["image_preprocessing"], {"vessel-1": [{"enabled": False}]})
        self.assertIn("observed-workloads", ref["missing"])
        self.assertEqual(ref["fingerprint"], integration.fingerprint(ref["conditions"]))
