"""Run application and study suites independently, retaining failures and available coverage."""

import argparse
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "application": ROOT / "modules/harbour-fl-engine",
    "benchmark": ROOT / "benchmarking",
    "scheduling": ROOT / "experiments/scheduling",
    "scaling": ROOT / "benchmarking/scaling",
    "integration": ROOT / "modules/harbour-fl-engine",
    "controllers": ROOT.parents[1] / "experiments/reliability-benchmarks/controllers/tests",
}
INTEGRATION = {"test_core_integration.py", "test_resume.py"}


def run_suite(name):
    folder = SUITES[name]
    sys.path[:0] = [str(folder), str(ROOT), str(ROOT / "src")]
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for path in sorted(folder.glob("test_*.py")):
        if name in ("application", "integration") and ((path.name in INTEGRATION) != (name == "integration")):
            continue
        suite.addTests(loader.loadTestsFromName(path.stem))
    if not suite.countTestCases():
        raise RuntimeError("No tests found for " + name)
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--integration", action="store_true")
    parser.add_argument("--suite", choices=SUITES)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.suite:
        return run_suite(args.suite)
    suites = ["integration"] if args.integration else ["application", "benchmark", "scheduling", "controllers"]
    if not args.integration:
        if os.name == "posix":
            suites.append("scaling")
        else:
            print("Scaling tests require POSIX file locks; they run on Linux and macOS.", flush=True)
        print("Real Core recovery SDK tests are separate: mise run test:integration", flush=True)
    report = ROOT / "coverage/python.xml"
    if args.coverage:
        report.parent.mkdir(exist_ok=True)
        report.unlink(missing_ok=True)
        subprocess.run([sys.executable, "-m", "coverage", "erase"], check=True)
    failed = False
    for name in suites:
        command = [sys.executable]
        if args.coverage:
            command += ["-m", "coverage", "run", "--append"]
        command += [str(Path(__file__).resolve()), "--suite", name]
        result = subprocess.run(command, check=False)
        failed |= result.returncode != 0
    if args.coverage:
        subprocess.run([sys.executable, "-m", "coverage", "xml"], check=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
