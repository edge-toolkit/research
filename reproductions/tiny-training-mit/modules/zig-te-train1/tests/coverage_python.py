"""Write coverage evidence even when a unit test fails, retaining its exit status."""

import subprocess
import sys
from pathlib import Path


def main():
    report = Path("modules/zig-te-train1/coverage/python.xml")
    report.parent.mkdir(parents=True, exist_ok=True)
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
            "modules/zig-te-train1/tests/python",
        ],
        check=False,
    )
    subprocess.run([sys.executable, "-m", "coverage", "xml"], check=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
