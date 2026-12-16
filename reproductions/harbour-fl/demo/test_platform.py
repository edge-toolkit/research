"""Check the standalone demo's native runtime paths and toolchain selection."""

import os
import unittest
from unittest.mock import patch

from demo import build, run


class PlatformTests(unittest.TestCase):
    def test_windows_keeps_drive_letters_and_puts_python_dll_on_path(self):
        paths = [r"D:\research checkout\src", r"C:\demo\venv\Lib\site-packages"]
        with patch.dict(os.environ, PATH=r"C:\tools"), patch.object(run.sys, "base_prefix", r"C:\Python"):
            env = run.python_paths(paths, windows=True)
        self.assertEqual(env["PYTHONPATH"].split(";"), paths[::-1])
        self.assertNotIn("PYO3_PYTHONPATH", env)
        self.assertEqual(env["PATH"], r"C:\Python;C:\tools")

    def test_unix_preserves_core_path_order(self):
        paths = ["/research checkout/src", "/demo/venv/lib/site-packages"]
        self.assertEqual(run.python_paths(paths, windows=False), {"PYO3_PYTHONPATH": ":".join(paths)})

    def test_alternate_windows_toolchain_does_not_replace_msvc(self):
        toolchain = "stable-x86_64-pc-windows-msvc"
        with (
            patch.multiple(build, WINDOWS=True, TOOLCHAIN=toolchain),
            patch.object(build, "output", side_effect=["stable-x86_64-pc-windows-gnu (default)", ""]),
            patch.object(build, "bindgen_tool", return_value="bindgen"),
            patch.object(build.subprocess, "run") as command,
        ):
            command.return_value.returncode = 0
            build.setup_tools()
        self.assertEqual(
            command.call_args_list[0].args[0], ["rustup", "toolchain", "install", toolchain, "--profile", "minimal"]
        )
        self.assertEqual(
            command.call_args_list[1].args[0],
            ["rustup", "target", "add", "--toolchain", toolchain, "wasm32-unknown-unknown"],
        )
