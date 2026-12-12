"""Retain the test exit status while exporting available server coverage."""

import subprocess
import sys
from pathlib import Path


def main():
    report = Path("coverage/python.xml")
    report.parent.mkdir(exist_ok=True)
    report.unlink(missing_ok=True)
    subprocess.run([sys.executable, "-m", "coverage", "erase"], check=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "-m",
            "unittest",
            "discover",
            "-s",
            "modules/split-learning-server/tests",
        ],
        check=False,
    )
    subprocess.run([sys.executable, "-m", "coverage", "xml"], check=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
