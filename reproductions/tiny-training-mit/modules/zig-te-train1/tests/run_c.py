"""Build the real C bridge and model helpers with generated-model boundary doubles."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tool(name):
    if os.environ.get("LLVM_BIN"):
        return str(Path(os.environ["LLVM_BIN"]) / (name + (".exe" if os.name == "nt" else "")))
    if sys.platform == "darwin":
        return subprocess.check_output(["xcrun", "--sdk", "macosx", "--find", name], text=True).strip()
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"Install Clang and LLVM tools, or set LLVM_BIN; missing {name}")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "coverage" / ("c" if args.coverage else "c-test")
    folder.mkdir(parents=True, exist_ok=True)
    binary = folder / ("bridge-test.exe" if os.name == "nt" else "bridge-test")
    report = ROOT / "coverage/c.lcov"
    if args.coverage:
        report.unlink(missing_ok=True)
    sources = [ROOT / "src/bridge.c", ROOT / "src/te_model_helpers.c"]
    command = [
        tool("clang"),
        "-std=c11",
        "-O0",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I" + str(ROOT / "shim"),
        "-I" + str(ROOT / "tests/c"),
        "-DINPUT_W=2",
        "-DINPUT_H=2",
        "-DINPUT_C=3",
        "-DNUM_CLASSES=10",
        "-DPOOLED_COUNT=2",
        "-DPEAK_MEM_VALUE=100",
        "-DMODEL_SIZE_VALUE=200",
        "-DFT_FULL_SRAM=300",
        "-DFT_SU_SRAM=200",
        "-DFT_SUR_SRAM=100",
        '-DBACKEND_NAME="test-model"',
    ]
    if sys.platform == "darwin":
        # Xcode toolchains may otherwise fail with "'string.h' file not found".
        sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
        command += ["-isysroot", sdk]
    if args.coverage:
        command += ["-fprofile-instr-generate", "-fcoverage-mapping"]
        if os.name == "nt":
            # Avoid link.exe profile-section padding that can cause "symbol name is empty".
            command += ["-fuse-ld=lld"]
    command += [str(path) for path in sources] + [str(ROOT / "tests/c/bridge_test.c"), "-o", str(binary)]
    subprocess.run(command, check=True)
    raw = folder / "bridge.profraw"
    raw.unlink(missing_ok=True)
    result = subprocess.run([str(binary)], env={**os.environ, "LLVM_PROFILE_FILE": str(raw)}, check=False)
    if args.coverage:
        profile = folder / "bridge.profdata"
        subprocess.run([tool("llvm-profdata"), "merge", "-sparse", str(raw), "-o", str(profile)], check=True)
        with report.open("w", encoding="utf-8") as output:
            subprocess.run(
                [
                    tool("llvm-cov"),
                    "export",
                    "-format=lcov",
                    "-instr-profile=" + str(profile),
                    str(binary),
                    *map(str, sources),
                ],
                stdout=output,
                check=True,
            )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
