"""Launch the isolated four-agent demo. The browser controls the training start."""

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from demo.build import CACHE, CORE, REVISION, ROOT, VENV_PYTHON, WASM, WINDOWS
from demo.dataset import resolve

AGENTS = ("vessel-1", "vessel-2", "vessel-3", "vessel-coordinator")
ENGINE = ROOT / "modules/harbour-fl-engine"
HTTP_PORT = 8080
HTTPS_PORT = 8443


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def check_running(processes):
    for name, (process, log) in processes.items():
        if process.poll() is not None:
            raise RuntimeError(f"{name} stopped. See {log}\n{log.read_text(errors='replace')[-1200:]}")


def wait_for_hub(processes, directory):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        check_running(processes)
        try:
            with opener.open(f"http://127.0.0.1:{HTTP_PORT}/health", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"Hub startup timed out. See {directory}/hub.log")


def python_paths(paths, *, windows):
    """Core splits PYO3_PYTHONPATH on colons, including Windows drive letters."""
    if windows:
        return {"PYTHONPATH": ";".join(map(str, reversed(paths))), "PATH": sys.base_prefix + ";" + os.environ["PATH"]}
    return {"PYO3_PYTHONPATH": ":".join(map(str, paths))}


def main():
    dataset = resolve(demo=True)
    for port in (HTTP_PORT, HTTPS_PORT):
        with socket.socket() as probe:
            if WINDOWS:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("0.0.0.0", port))
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=CACHE))
    print(f"Logs and model storage: {directory}", flush=True)
    paths = [
        ROOT / "src",
        ENGINE / "pkg",
        CORE / "libs/python-edge-toolkit",
        CORE / "generated/python-ws",
        CORE / "libs/python-org",
        subprocess.check_output(
            [VENV_PYTHON, "-X", "utf8", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            encoding="utf-8",
        ).strip(),
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "WS_",
                "PYO3_",
                "MODULES_",
                "OTLP_",
                "RECOVERY_",
                "HARBOUR_FL_",
                "ET_BENCHMARK_",
                "PYTHON",
            )
        )
    }
    env.update(
        PYTHONHOME=sys.base_prefix,
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        **python_paths(paths, windows=WINDOWS),
        HARBOUR_FL_DATA_ROOT=str(dataset),
        HARBOUR_FL_DEMO_RESULTS="1",
        HARBOUR_FL_DEMO_GROUP="harbour-fl-grid",
        HARBOUR_FL_ROUNDS="10",
        HARBOUR_FL_TORCH_THREADS="1",
        HARBOUR_FL_BATCH_SIZE="32",
        HARBOUR_FL_LOCAL_EPOCHS="1",
        HARBOUR_FL_DEVICE="cpu",
        HARBOUR_FL_TRAINING_SEED="17",
        HARBOUR_FL_RESUME="false",
        WS_CONNECTION_TIMEOUT="off",
        WS_SERVER_URL=f"ws://127.0.0.1:{HTTP_PORT}/ws",
        RUNNER_MODULE="et_ws_pyo3_harbour_fl_demo",
        RUST_LOG="warn",
    )
    processes = {}
    with ExitStack() as stack:

        def launch(name, binary, *, owner=stack, folder=directory, **settings):
            log = owner.enter_context((folder / f"{name}.log").open("w"))
            process = subprocess.Popen(
                [CORE / "target/debug" / (binary + ".exe" if WINDOWS else binary)],
                cwd=folder,
                env={**env, **settings},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=not WINDOWS,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0,
            )
            owner.callback(stop, process)
            processes[name] = process, Path(log.name)

        launch(
            "hub",
            "et-ws-server",
            MODULES_PATHS=",".join(map(str, [ROOT / "demo", ENGINE, WASM])),
            MODULES_ROOT="harbour-fl-demo",
            MODULES_MISE_DISCOVER="false",
            HTTP_WORKERS="2",
            STORAGE_URL=(directory / "storage").as_uri(),
        )
        wait_for_hub(processes, directory)

        def wait_for_workers(folder):
            deadline = time.monotonic() + 180
            while not all((folder / (agent + ".ready")).exists() for agent in processes if agent != "hub"):
                check_running(processes)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Worker startup timed out. See {folder}")
                time.sleep(0.25)

        number = 0
        while True:
            number += 1
            job = f"{env['HARBOUR_FL_DEMO_GROUP']}-{number}"
            folder = directory / job
            folder.mkdir()
            restart = folder / "run-again"
            with ExitStack() as workers:
                for name in AGENTS:
                    coordinator = name == "vessel-coordinator"
                    if coordinator and number > 1:
                        wait_for_workers(folder)
                    launch(
                        name,
                        "et-ws-pyo3-runner",
                        owner=workers,
                        folder=folder,
                        WS_AGENT_ID=name,
                        HARBOUR_FL_JOB_ID=job,
                        HARBOUR_FL_ROLE="coordinator" if coordinator else "client",
                        HARBOUR_FL_CLIENT_ID="" if coordinator else name.replace("-", "_"),
                        HARBOUR_FL_READINESS_FILE=str(folder / (name + ".ready")),
                        HARBOUR_FL_DEMO_RESTART=str(restart) if coordinator else "",
                        HARBOUR_FL_AUTO_START="true" if coordinator and number > 1 else "false",
                    )
                wait_for_workers(folder)
                print(f"Core {REVISION[:12]} ready. Run {number} at https://localhost:{HTTPS_PORT}/", flush=True)
                while not restart.exists():
                    check_running(processes)
                    time.sleep(0.25)
            for name in AGENTS:
                del processes[name]


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        print("Demo stopped.")
