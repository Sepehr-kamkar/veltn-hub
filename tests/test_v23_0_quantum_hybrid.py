"""Veltn Core v23.0.0 — Unit tests for Hybrid Quantum Engine (Statevector + OpenQASM 3.0, PQC Vault, 4x Vector Quantization, SQA & AutoRouter)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from core.veltn_autorouter import VeltnAutoRouter
from core.veltn_quantum import VeltnPostQuantumVault, VeltnQuantumEngine
from core.version import VERSION


class TestVeltnQuantumHybridV23(unittest.TestCase):
    def test_version_and_auto_backend_detection(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        with tempfile.TemporaryDirectory() as td:
            qe = VeltnQuantumEngine(Path(td))
            st = qe.detect_quantum_backends()
            self.assertIn(st["active_backend"], ("qpu_cloud_auto", "sdk_local_simulator", "veltn_native_statevector"))
            self.assertEqual(st["qasm_version"], "OpenQASM 3.0")

    def test_bell_state_entanglement_openqasm3_and_binary_storage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qe = VeltnQuantumEngine(Path(td))
            gates = [{"gate": "H", "target": 0}, {"gate": "CX", "control": 0, "target": 1}]
            res = qe.run_circuit(num_qubits=2, gates=gates, shots=1000, seed=7)
            self.assertTrue(res["ok"])
            # Bell state |00> + |11> must have ~0.5 probability each and 0 for |01>, |10>
            self.assertAlmostEqual(res["probabilities"]["00"], 0.5, places=4)
            self.assertAlmostEqual(res["probabilities"]["11"], 0.5, places=4)
            self.assertNotIn("01", res["probabilities"])
            self.assertIn("OPENQASM 3.0;", res["openqasm3"])
            self.assertIn("cx q[0], q[1];", res["openqasm3"])

            # Binary .vqstate persistence roundtrip
            saved = qe.save_quantum_state("bell_pair", res["_raw_state"])
            loaded = qe.load_quantum_state(saved)
            self.assertEqual(len(loaded), 4)
            self.assertAlmostEqual(abs(loaded[0]) ** 2, 0.5, places=6)
            self.assertAlmostEqual(abs(loaded[3]) ** 2, 0.5, places=6)

    def test_post_quantum_vault_seal_open_and_tamper_detection(self) -> None:
        vault = VeltnPostQuantumVault()
        secret = b"veltn-sovereign-master-key-256bit"
        payload = "داده‌های محرمانه وکتور دیتابیس ولن".encode("utf-8")
        env = vault.seal(payload, secret)
        opened = vault.open(env, secret)
        self.assertEqual(opened, payload)

        # Tampering with ciphertext must raise
        tampered = dict(env)
        tampered["ciphertext"] = "AAAA" + env["ciphertext"][4:]
        with self.assertRaises(Exception):
            vault.open(tampered, secret)

    def test_quantum_inspired_4x_quantization_and_sqa_optimizer(self) -> None:
        orig = [math.sin(i * 0.17) for i in range(64)]
        q_bytes, scale = VeltnQuantumEngine.quantize_vector_4x(orig)
        self.assertEqual(len(q_bytes), 64)  # 64 bytes vs 256 bytes float32 = 4x compression
        restored = VeltnQuantumEngine.dequantize_vector_4x(q_bytes, scale)
        max_err = max(abs(a - b) for a, b in zip(orig, restored))
        self.assertLess(max_err, 0.02)

        costs = [
            [1.0, 9.0, 8.0],
            [9.0, 1.0, 7.0],
            [8.0, 7.0, 1.0],
        ]
        opt = VeltnQuantumEngine.simulated_quantum_annealing_optimize(costs, steps=120, seed=1)
        self.assertEqual(opt["assignment"], [0, 1, 2])
        self.assertAlmostEqual(opt["total_cost"], 3.0, places=4)

    def test_autorouter_detects_quantum_automatically(self) -> None:
        router = VeltnAutoRouter()
        d1 = router.route("یک مدار کوانتومی Bell State با Qiskit و OpenQASM بساز")
        self.assertEqual(d1.strategy, "quantum_hybrid")
        self.assertTrue(d1.deep)


if __name__ == "__main__":
    unittest.main()
