"""Tests for exact llama.cpp GGML binary decoders (F16, Q4_0, Q8_0, Q4_K 256-weight super-blocks) & modular UI JS."""

from __future__ import annotations

import os
import struct
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_vk_engine import _decode_ggml_tensor
from scripts.translate_locales import process_locales
from ui.server import create_server

ROOT = Path(__file__).resolve().parents[1]


class TestGGMLDecodersAndModularUI(unittest.TestCase):
    def test_exact_ggml_f16_q4_0_q8_0_and_q4_k_binary_decoders(self) -> None:
        # 1. GGML_TYPE_F16 (type 1)
        f16_src = np.array([1.5, -2.25, 0.0, 3.5], dtype=np.float16)
        dec_f16 = _decode_ggml_tensor(f16_src.tobytes(), 0, 4, 1)
        self.assertIsNotNone(dec_f16)
        self.assertLess(float(np.max(np.abs(dec_f16 - f16_src.astype(np.float32)))), 1e-6)

        # 2. GGML_TYPE_Q4_0 (type 2): 2B f16 scale d=0.5 + 16B nibbles (lo=10->+2, hi=6->-2)
        d_q4 = np.array([0.5], dtype=np.float16).tobytes()
        nibbles = bytes([((6 << 4) | 10)] * 16)
        dec_q4 = _decode_ggml_tensor(d_q4 + nibbles, 0, 32, 2)
        self.assertIsNotNone(dec_q4)
        self.assertEqual(dec_q4.shape, (32,))
        self.assertAlmostEqual(float(dec_q4[0]), 1.0, places=5)
        self.assertAlmostEqual(float(dec_q4[16]), -1.0, places=5)

        # 3. GGML_TYPE_Q8_0 (type 8): 2B f16 scale d=0.25 + 32 int8 values
        d_q8 = np.array([0.25], dtype=np.float16).tobytes()
        q8_vals = np.arange(-16, 16, dtype=np.int8)
        dec_q8 = _decode_ggml_tensor(d_q8 + q8_vals.tobytes(), 0, 32, 8)
        self.assertIsNotNone(dec_q8)
        self.assertLess(float(np.max(np.abs(dec_q8 - (q8_vals.astype(np.float32) * 0.25)))), 1e-5)

        # 4. GGML_TYPE_Q4_K (type 12): 256-weight super-block = 144 bytes
        # d=0.5, dmin=0.25, scales[0..7]=2, mins[0..7]=1, all nibbles=3 -> d1*3 - m1 = (0.5*2)*3 - (0.25*1) = 2.75
        blk = bytearray(144)
        blk[0:2] = np.array([0.5], dtype=np.float16).tobytes()
        blk[2:4] = np.array([0.25], dtype=np.float16).tobytes()
        # sc_bytes[0..3]=2 (scales[0..3]=2), sc_bytes[4..7]=1 (mins[0..3]=1), sc_bytes[8..11]=(1<<4)|2 (scales[4..7]=2, mins[4..7]=1)
        blk[4:8] = bytes([2, 2, 2, 2])
        blk[8:12] = bytes([1, 1, 1, 1])
        blk[12:16] = bytes([(1 << 4) | 2] * 4)
        blk[16:144] = bytes([(3 << 4) | 3] * 128)
        dec_q4k = _decode_ggml_tensor(bytes(blk), 0, 256, 12)
        self.assertIsNotNone(dec_q4k)
        self.assertEqual(dec_q4k.shape, (256,))
        self.assertLess(float(np.max(np.abs(dec_q4k - 2.75))), 1e-4)

    def test_modular_ecosystem_js_served_and_locale_check_tool(self) -> None:
        rep = process_locales(ROOT / "locales", dry_run=True)
        self.assertGreaterEqual(len(rep["locales"]), 40)

        ui_txt = (ROOT / "ui/index.html").read_text(encoding="utf-8")
        self.assertIn('/static/veltn_ecosystem.js', ui_txt)
        self.assertTrue((ROOT / "ui/static/veltn_ecosystem.js").is_file())

        with tempfile.TemporaryDirectory() as td:
            old_dd = os.environ.get("VELTN_DATA_DIR")
            os.environ["VELTN_DATA_DIR"] = td
            try:
                orch = OmniEdgeOrchestrator(
                    root_dir=ROOT,
                    policy_path=ROOT / "deployment_policy.json",
                    db_path=Path(td) / "m.db",
                    audit_log_path=Path(td) / "audit.log",
                )
                srv = create_server(orch, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/static/veltn_ecosystem.js", timeout=5) as r:
                        self.assertEqual(r.status, 200)
                        js = r.read().decode("utf-8")
                        self.assertIn("ecoRefreshAll", js)
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                if old_dd is None:
                    os.environ.pop("VELTN_DATA_DIR", None)
                else:
                    os.environ["VELTN_DATA_DIR"] = old_dd


if __name__ == "__main__":
    unittest.main()
