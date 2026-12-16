"""Build one revision of the hub, native runner and browser client outside the checkout."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import tomllib

REVISION = "6cb4fdece1f5406e87b2e883670f2efed739f115"
ORIGIN = "https://github.com/edge-toolkit/core.git"
ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "harbour-fl/demo" / REVISION
CORE = CACHE / "core"
WASM = CACHE / "wasm-agent"
WINDOWS = sys.platform == "win32"
TOOLCHAIN = "stable-x86_64-pc-windows-msvc" if WINDOWS else "stable"
WASM_TARGET = "wasm32-unknown-unknown"
VENV = CACHE / "venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")


def output(*command):
    return subprocess.check_output(command, text=True).strip()


def checkout():
    """Fetch into a fresh directory so an interrupted download never becomes the cached checkout."""
    CACHE.mkdir(parents=True, exist_ok=True)
    if not CORE.exists():
        with tempfile.TemporaryDirectory(dir=CACHE) as temporary:
            source = Path(temporary) / "core"
            subprocess.run(["git", "init", "-q", source], check=True)
            if WINDOWS:
                subprocess.run(["git", "config", "--local", "core.longpaths", "true"], cwd=source, check=True)
            subprocess.run(
                ["git", "fetch", "--no-tags", "--depth=1", ORIGIN, REVISION],
                cwd=source,
                check=True,
            )
            subprocess.run(["git", "checkout", "--detach", REVISION], cwd=source, check=True)
            source.rename(CORE)
    if output("git", "-C", CORE, "rev-parse", "HEAD") != REVISION or output("git", "-C", CORE, "status", "--porcelain"):
        raise RuntimeError(f"Unexpected Core revision or changes in {CORE}. Move the cache aside and retry.")


def setup_python():
    """Windows virtual environments use a launcher rather than a symlink to the base interpreter."""
    config = VENV / "pyvenv.cfg"
    home = f"home = {Path(sys.executable).parent}"
    if not VENV_PYTHON.is_file() or not config.is_file() or home not in config.read_text(encoding="utf-8").splitlines():
        subprocess.run(["uv", "venv", "--clear", "--python", sys.executable, VENV], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            VENV_PYTHON,
            "--torch-backend",
            "cpu",
            "-r",
            ROOT / "pyproject.toml",
            "-r",
            CORE / "generated/python-ws/pyproject.toml",
        ],
        check=True,
    )


def setup_tools():
    """Use the same rustup toolchain for the host binaries and the browser target."""
    installed = output("rustup", "toolchain", "list").splitlines()
    if not any(line.startswith(TOOLCHAIN + (" " if WINDOWS else "-")) or line == TOOLCHAIN for line in installed):
        subprocess.run(["rustup", "toolchain", "install", TOOLCHAIN, "--profile", "minimal"], check=True)
    if WASM_TARGET not in output("rustup", "target", "list", "--installed", "--toolchain", TOOLCHAIN).splitlines():
        subprocess.run(["rustup", "target", "add", "--toolchain", TOOLCHAIN, WASM_TARGET], check=True)
    tool = bindgen_tool()
    if subprocess.run(["mise", "where", tool], capture_output=True, check=False).returncode:
        subprocess.run(["mise", "install", tool], check=True)


def build():
    """Compile the native and browser targets with the tools prepared by mise."""
    env = dict(
        os.environ,
        PYO3_PYTHON=sys.executable,
        CARGO_PROFILE_DEV_DEBUG="0",
        CARGO_INCREMENTAL="0",
    )
    env.pop("CARGO_BUILD_TARGET", None)
    env.pop("CARGO_TARGET_DIR", None)
    # Cargo runs in the downloaded checkout. Keep activated tools, but prevent
    # shims such as cc from invoking mise there and loading Core's config.
    data = Path(env.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    shims = Path(env.get("MISE_DATA_DIR", data / "mise")) / "shims"
    env["PATH"] = os.pathsep.join(entry for entry in env["PATH"].split(os.pathsep) if Path(entry) != shims)
    cargo = ["rustup", "run", TOOLCHAIN, "cargo", "build", "--locked", "--quiet"]
    features = "et-ws-server/modules,et-ws-server/storage,et-ws-server/tls-self-signed"
    subprocess.run(
        [
            *cargo,
            "--no-default-features",
            "--features",
            features,
            "-p",
            "et-ws-server",
            "-p",
            "et-ws-pyo3-runner",
        ],
        cwd=CORE,
        env=env,
        check=True,
    )
    subprocess.run(
        [*cargo, "--target", WASM_TARGET, "-p", "et-ws-wasm-agent"],
        cwd=CORE,
        env=env,
        check=True,
    )
    bind_browser(WASM_TARGET)


def bindgen_tool():
    packages = tomllib.loads((CORE / "Cargo.lock").read_text(encoding="utf-8"))["package"]
    version = next(p["version"] for p in packages if p["name"] == "wasm-bindgen")
    return f"github:wasm-bindgen/wasm-bindgen@{version}"


def bind_browser(target):
    binary = CORE / "target" / target / "debug/et_ws_wasm_agent.wasm"
    manifest = WASM / "package.json"
    if (
        manifest.exists()
        and manifest.stat().st_mtime_ns >= binary.stat().st_mtime_ns
        and all((WASM / filename).is_file() for filename in ("et_ws_wasm_agent_bg.wasm", "et_ws_wasm_agent.js"))
    ):
        return
    executable = Path(output("mise", "where", bindgen_tool())) / ("wasm-bindgen.exe" if WINDOWS else "wasm-bindgen")
    manifest.unlink(missing_ok=True)
    subprocess.run([executable, "--target", "web", "--out-dir", WASM, binary], check=True)
    manifest.write_text(json.dumps({"name": "et-ws-wasm-agent", "type": "module"}))


if __name__ == "__main__":
    tasks = {"core": checkout, "python": setup_python, "tools": setup_tools, "build": build}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tasks, nargs="?", default="build")
    tasks[parser.parse_args().task]()
