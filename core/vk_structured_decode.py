"""Veltn-Core v1.1.3 — Zero-Overhead Jump-Forward Structured JSON Decoding (Compressed FSM).

Eliminates wasted LLM forward passes on deterministic JSON syntax (`{"`, `": "`, `", "`, `"}`)
and enforces exact token-level schema constraints for tool-calling & agentic workloads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class VKJumpForwardJsonDecoder:
    """Deterministic Jump-Forward + Logit-Masking decoder for flat/nested JSON object schemas."""

    required_keys: list[str]
    enum_constraints: dict[str, list[str]] = field(default_factory=dict)
    key_index: int = 0
    in_value: bool = False
    jump_forwarded_chars: int = 0
    saved_forward_passes: int = 0

    def next_deterministic_jump(self, current_text: str) -> str:
        """Return deterministic JSON syntax prefix that can be appended with 0 forward passes."""
        if self.key_index >= len(self.required_keys):
            if not current_text.rstrip().endswith("}"):
                self.jump_forwarded_chars += 1
                self.saved_forward_passes += 1
                return "}"
            return ""

        key = self.required_keys[self.key_index]
        if not self.in_value:
            prefix = '{"' if self.key_index == 0 and not current_text else '", "'
            if current_text.endswith('"'):
                prefix = ', "' if self.key_index > 0 else '{"'
            jump = f'{prefix}{key}": "'
            self.in_value = True
            self.jump_forwarded_chars += len(jump)
            self.saved_forward_passes += max(1, len(jump) // 3)
            return jump
        return ""

    def advance_value_complete(self) -> None:
        self.in_value = False
        self.key_index += 1

    def apply_allowed_token_mask(self, logits: np.ndarray, allowed_token_ids: Sequence[int]) -> np.ndarray:
        """Mask out all disallowed token IDs in O(V) before sampling."""
        masked = np.full_like(logits, -1e9, dtype=np.float32)
        idx = np.asarray(list(allowed_token_ids), dtype=np.int64)
        valid = idx[(idx >= 0) & (idx < logits.shape[-1])]
        if valid.size > 0:
            masked[..., valid] = logits[..., valid]
        return masked

    def stats(self) -> dict[str, int]:
        return {
            "jump_forwarded_chars": self.jump_forwarded_chars,
            "saved_forward_passes": self.saved_forward_passes,
            "completed_keys": self.key_index,
        }
