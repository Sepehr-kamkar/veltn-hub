"""Tests for transparent FFI library bridge and auditable native binary compilation."""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.native_bridge import NativeLibraryBridge, TransparentBinaryBuilder
from core.policy import DeploymentPolicy
from firewall.supervisor import IndependentSupervisor, PromptFirewall


class TestNativeBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(dir=str(ROOT_DIR))
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base))
        self.sup = IndependentSupervisor(self.policy, self.base / "audit.jsonl")
        self.fw = PromptFirewall()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_ctypes_ffi_loads_standard_math_library(self) -> None:
        bridge = NativeLibraryBridge(self.sup)
        libm = bridge.load_library("m")
        libm.sqrt.argtypes = [ctypes.c_double]
        libm.sqrt.restype = ctypes.c_double
        self.assertAlmostEqual(libm.sqrt(144.0), 12.0)

    def test_transparent_c_binary_compilation_and_firewall(self) -> None:
        builder = TransparentBinaryBuilder(self.sup, self.fw)

        blocked = builder.compile_c_binary("int main(){ system(\"rm -rf /\"); return 0; }", self.base / "bin")
        self.assertFalse(blocked.ok)

        clean_c = '#include <stdio.h>\nint main(void) { printf("omniedge_native_ok\\n"); return 0; }\n'
        res = builder.compile_c_binary(clean_c, self.base / "bin", binary_name="hello_tool")
        if shutil.which("gcc") or shutil.which("clang"):
            self.assertTrue(res.ok)
            self.assertEqual(len(res.sha256), 64)
            manifest = json.loads((self.base / "bin" / "hello_tool.manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["obfuscated"])
            run = subprocess.run([res.binary_path], capture_output=True, text=True, timeout=5)
            self.assertEqual(run.stdout.strip(), "omniedge_native_ok")
        else:
            self.assertFalse(res.ok)
            self.assertIn("No C compiler", res.note)


if __name__ == "__main__":
    unittest.main(verbosity=2)
