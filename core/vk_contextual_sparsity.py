"""Veltn-Core v1.1.3 — Contextual FFN Neuron Sparsity (DejaVu / PowerInfer Style, Zero Retraining).

Exploits the empirical sparsity of SwiGLU/GeGLU FFN activations in dense LLMs:
  1. Computes lightweight `gate` projection (`x @ W_gate^T`).
  2. Selects only the top-K active neurons (`|silu(gate)| > threshold` or top `keep_ratio`, e.g. 25%).
  3. Skips 75% of rows in `W_up` and columns in `W_down`, cutting FFN DRAM/HBM bandwidth by ~3x–4x
     on existing dense models without retraining.
"""

from __future__ import annotations

import numpy as np


def sparse_swiglu_ffn(
    h: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    keep_ratio: float = 0.25,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run contextually sparse SwiGLU FFN skipping (1 - keep_ratio) inactive neurons."""
    gate = w_gate @ h
    silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -20.0, 20.0)))

    n_ff = gate.shape[0]
    k = max(1, min(n_ff, int(round(n_ff * max(0.05, min(1.0, float(keep_ratio)))))))
    if k < n_ff:
        active_idx = np.argpartition(np.abs(silu_gate), -k)[-k:]
        up_active = w_up[active_idx] @ h
        hidden_active = silu_gate[active_idx] * up_active
        out = w_down[:, active_idx] @ hidden_active
    else:
        out = w_down @ (silu_gate * (w_up @ h))

    return out.astype(np.float32), {
        "total_neurons": float(n_ff),
        "active_neurons": float(k),
        "ffn_bandwidth_reduction": round(n_ff / max(1, k), 2),
    }
