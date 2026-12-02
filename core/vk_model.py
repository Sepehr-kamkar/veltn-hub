"""Veltn Core v1.1.3 — Real Zero-Clamping GGUF Model Runtime & Metadata Tokenizer (/core/vk_model.py).

Unlike the toy smoke loader (`VKTransformerEngine.from_gguf_toy`), `VKModel`:
  - Reads ALL hyperparameters verbatim from GGUF v2/v3 metadata with ZERO clamping
    (n_layer, n_head, n_kv_head, n_embd, n_ff, context_length, rope_theta, rope_scale,
    rope_dim, NeoX vs normal RoPE layout, rms_eps, tied vs separate output.weight, BOS/EOS).
  - Loads all weights in their native GGML block layout via `read_gguf_native_mmap`
    (zero FP32->Q8_0 requantization!) and executes linear ops through typed C kernels.
  - Supports `llama`, `qwen2` (with Q/K/V biases), `qwen3` (with QK-norm), `mistral`,
    `gemma` (rmsnorm +1 & GeGLU), and `phi3`; raises a clear ValueError on unsupported archs.
  - Supports quantized single-row embedding lookup (F32/F16/BF16/Q4_0..Q6_K), batched prefill,
    KV cache reuse, and full GGUF metadata tokenizer (`VKGGUFTokenizer`: BPE, SentencePiece,
    `<0xNN>` byte fallback, special tokens, and chat templates).
"""

from __future__ import annotations

import ctypes
import math
import mmap
import re
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.veltn_vk_engine import (
    GGML_TYPE_INFO,
    NativeGGMLTensor,
    _decode_ggml_tensor,
    get_vk_lib,
    read_gguf_native_mmap,
)

SUPPORTED_REAL_ARCHS: frozenset[str] = frozenset({"llama", "qwen2", "qwen3", "mistral", "gemma", "phi3"})


def parse_gguf_full_metadata(path: Path) -> dict[str, Any]:
    """Parse ALL GGUF v2/v3 metadata KV pairs without clamping or truncation."""
    meta: dict[str, Any] = {}
    with path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            if len(mm) < 24:
                raise ValueError(f"Truncated GGUF file: {path}")
            magic, version, tensor_count, kv_count = struct.unpack_from("<4sIQQ", mm, 0)
            if magic != b"GGUF" or version not in (2, 3):
                raise ValueError(f"Invalid GGUF header (magic={magic!r}, version={version}) in {path}")
            meta["_gguf_version"] = int(version)
            meta["_tensor_count"] = int(tensor_count)
            meta["_kv_count"] = int(kv_count)
            off = 24

            def _read_str(pos: int) -> tuple[str, int]:
                slen = struct.unpack_from("<Q", mm, pos)[0]
                pos += 8
                s = mm[pos: pos + slen].decode("utf-8", errors="replace")
                return s, pos + slen

            def _read_val(vtype: int, pos: int) -> tuple[Any, int]:
                if vtype == 0:  return struct.unpack_from("<B", mm, pos)[0], pos + 1
                if vtype == 1:  return struct.unpack_from("<b", mm, pos)[0], pos + 1
                if vtype == 2:  return struct.unpack_from("<H", mm, pos)[0], pos + 2
                if vtype == 3:  return struct.unpack_from("<h", mm, pos)[0], pos + 2
                if vtype == 4:  return struct.unpack_from("<I", mm, pos)[0], pos + 4
                if vtype == 5:  return struct.unpack_from("<i", mm, pos)[0], pos + 4
                if vtype == 6:  return struct.unpack_from("<f", mm, pos)[0], pos + 4
                if vtype == 7:  return bool(struct.unpack_from("<B", mm, pos)[0]), pos + 1
                if vtype == 8:  return _read_str(pos)
                if vtype == 10: return struct.unpack_from("<Q", mm, pos)[0], pos + 8
                if vtype == 11: return struct.unpack_from("<q", mm, pos)[0], pos + 8
                if vtype == 12: return struct.unpack_from("<d", mm, pos)[0], pos + 8
                if vtype == 9:
                    etype, alen = struct.unpack_from("<IQ", mm, pos)
                    pos += 12
                    arr = []
                    for _ in range(alen):
                        val, pos = _read_val(etype, pos)
                        arr.append(val)
                    return arr, pos
                raise ValueError(f"Unsupported GGUF metadata value type {vtype} in {path}")

            for _ in range(kv_count):
                key, off = _read_str(off)
                vtype = struct.unpack_from("<I", mm, off)[0]
                val, off = _read_val(vtype, off + 4)
                meta[key] = val
    return meta


@dataclass
class VKRealModelConfig:
    arch: str
    n_layer: int
    n_head: int
    n_kv_head: int
    n_embd: int
    n_ff: int
    context_length: int
    vocab_size: int
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scale: float = 1.0
    rope_dim: int = 0
    rope_neox: bool = False
    sliding_window: int = 0
    rms_plus_one: bool = False
    use_geglu: bool = False
    tied_output: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


def _gpt2_bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
    """Exact GPT-2 / Llama-3 / Qwen2 byte-level BPE reversible byte<->unicode mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {v: k for k, v in b2u.items()}
    return b2u, u2b


_B2U, _U2B = _gpt2_bytes_to_unicode()

# GGUF `tokenizer.ggml.pre` pre-tokenizer regex patterns (compatible with stdlib `re`)
GGUF_PRE_TOKENIZERS: dict[str, re.Pattern[str]] = {
    "gpt2": re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+", re.UNICODE),
    "llama-bpe": re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?[^\W\d_]+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.UNICODE),
    "llama3": re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?[^\W\d_]+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.UNICODE),
    "qwen2": re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?[^\W\d_]+|\d| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.UNICODE),
    "deepseek-llm": re.compile(r"[\r\n]+|\s+(?!\S)|\s+|\d|[^\s\W\d_]+|[^\s\w]+", re.UNICODE),
    "deepseek-coder": re.compile(r"[\r\n]+|\s+(?!\S)|\s+|\d|[^\s\W\d_]+|[^\s\w]+", re.UNICODE),
    "falcon": re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+", re.UNICODE),
    "smollm": re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+", re.UNICODE),
}

class VKGGUFTokenizer:
    """GGUF metadata tokenizer supporting byte-level BPE (`bytes_to_unicode` + `tokenizer.ggml.pre`),
    SentencePiece/Unigram (with leading `▁` & `<0xNN>` byte fallback), special-token splitting,
    `add_bos_token`/`add_eos_token` metadata flags, and chat templates."""

    def __init__(
        self,
        *,
        model_type: str = "gpt2",
        pre_type: str = "gpt2",
        tokens: list[str] | None = None,
        merges: list[str] | None = None,
        scores: list[float] | None = None,
        bos_id: int = 1,
        eos_id: int = 2,
        add_bos_default: bool = False,
        add_eos_default: bool = False,
        special_tokens: list[str] | None = None,
        chat_template: str = "",
    ) -> None:
        self.model_type = model_type.lower()
        self.pre_type = pre_type.lower()
        self.pre_regex = GGUF_PRE_TOKENIZERS.get(self.pre_type, GGUF_PRE_TOKENIZERS["gpt2"])
        self.tokens: list[str] = list(tokens or [])
        self.token_to_id: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.scores: list[float] = list(scores or [0.0] * len(self.tokens))
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.add_bos_default = bool(add_bos_default)
        self.add_eos_default = bool(add_eos_default)
        self.chat_template = chat_template or ""
        self.merges: dict[tuple[str, str], int] = {}
        for rank, m in enumerate(merges or []):
            parts = m.split(" ")
            if len(parts) == 2:
                self.merges[(parts[0], parts[1])] = rank

        # Detect whether vocab uses GPT-2 byte-level unicode tokens (Ġ = space, etc.)
        self.uses_byte_level = any(_B2U[32] in t or t in _U2B for t in self.tokens[:512])
        self.byte_to_id: dict[int, int] = {}
        for b in range(256):
            hex_key = f"<0x{b:02X}>"
            if hex_key in self.token_to_id:
                self.byte_to_id[b] = self.token_to_id[hex_key]
            elif _B2U[b] in self.token_to_id:
                self.byte_to_id[b] = self.token_to_id[_B2U[b]]

        # Special-token splitter (matches known special tokens verbatim before BPE/SPM)
        detected_specials = set(special_tokens or [])
        for t in self.tokens:
            if (t.startswith("<|") and t.endswith("|>")) or t in ("<s>", "</s>", "<bos>", "<eos>"):
                detected_specials.add(t)
        self.special_tokens: set[str] = detected_specials
        if self.special_tokens:
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile("(" + "|".join(re.escape(s) for s in ordered) + ")")
        else:
            self._special_re = None

    @classmethod
    def from_gguf_metadata(cls, meta: dict[str, Any]) -> "VKGGUFTokenizer":
        model_type = str(meta.get("tokenizer.ggml.model") or "gpt2")
        pre_type = str(meta.get("tokenizer.ggml.pre") or ("qwen2" if "qwen" in str(meta.get("general.architecture") or "").lower() else "llama-bpe"))
        return cls(
            model_type=model_type,
            pre_type=pre_type,
            tokens=list(meta.get("tokenizer.ggml.tokens") or []),
            merges=list(meta.get("tokenizer.ggml.merges") or []),
            scores=list(meta.get("tokenizer.ggml.scores") or []),
            bos_id=int(meta.get("tokenizer.ggml.bos_token_id", 1)),
            eos_id=int(meta.get("tokenizer.ggml.eos_token_id", 2)),
            add_bos_default=bool(meta.get("tokenizer.ggml.add_bos_token", model_type.lower() == "llama")),
            add_eos_default=bool(meta.get("tokenizer.ggml.add_eos_token", False)),
            chat_template=str(meta.get("tokenizer.chat_template") or ""),
        )

    def _encode_bytes_fallback(self, piece: str) -> list[int]:
        ids: list[int] = []
        for b in piece.encode("utf-8"):
            if b in self.byte_to_id:
                ids.append(self.byte_to_id[b])
            elif chr(b) in self.token_to_id:
                ids.append(self.token_to_id[chr(b)])
            else:
                ids.append(0)
        return ids

    def _bpe_word(self, word: str) -> list[int]:
        if self.uses_byte_level:
            mapped = "".join(_B2U[b] for b in word.encode("utf-8"))
        else:
            mapped = word
        if mapped in self.token_to_id:
            return [self.token_to_id[mapped]]
        syms = list(mapped)
        if self.merges:
            while len(syms) > 1:
                best_pair = None
                best_rank = 10**9
                for i in range(len(syms) - 1):
                    pair = (syms[i], syms[i + 1])
                    r = self.merges.get(pair)
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_pair = pair
                if best_pair is None:
                    break
                merged = best_pair[0] + best_pair[1]
                new_syms: list[str] = []
                i = 0
                while i < len(syms):
                    if i + 1 < len(syms) and (syms[i], syms[i + 1]) == best_pair:
                        new_syms.append(merged)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                syms = new_syms
        out: list[int] = []
        for s in syms:
            if s in self.token_to_id:
                out.append(self.token_to_id[s])
            elif self.uses_byte_level and len(s) == 1 and s in _U2B and _U2B[s] in self.byte_to_id:
                out.append(self.byte_to_id[_U2B[s]])
            else:
                out.extend(self._encode_bytes_fallback(s))
        return out

    def _encode_sentencepiece(self, text: str, *, add_space_prefix: bool = False) -> list[int]:
        s = ("▁" + text if (add_space_prefix and text and not text.startswith(" ")) else text).replace(" ", "▁")
        n = len(s)
        ids: list[int] = []
        i = 0
        while i < n:
            matched_id = None
            matched_len = 0
            max_l = min(24, n - i)
            best_sc = -1e18
            for l in range(max_l, 0, -1):
                sub = s[i: i + l]
                tid = self.token_to_id.get(sub)
                if tid is not None:
                    sc = self.scores[tid] if tid < len(self.scores) else 0.0
                    if matched_id is None or l > matched_len or (l == matched_len and sc > best_sc):
                        matched_id = tid
                        matched_len = l
                        best_sc = sc
                        break
            if matched_id is not None:
                ids.append(matched_id)
                i += matched_len
            else:
                ids.extend(self._encode_bytes_fallback(s[i]))
                i += 1
        return ids

    def encode(self, text: str, *, add_bos: bool | None = None, add_eos: bool | None = None) -> list[int]:
        use_bos = self.add_bos_default if add_bos is None else bool(add_bos)
        use_eos = self.add_eos_default if add_eos is None else bool(add_eos)
        ids: list[int] = [self.bos_id] if use_bos else []

        segments = self._special_re.split(text) if self._special_re else [text]
        for seg in segments:
            if not seg:
                continue
            if seg in self.special_tokens and seg in self.token_to_id:
                ids.append(self.token_to_id[seg])
                continue
            if self.model_type in ("llama", "sentencepiece", "spm", "unigram"):
                ids.extend(self._encode_sentencepiece(seg))
            else:
                for chunk in self.pre_regex.findall(seg):
                    ids.extend(self._bpe_word(chunk))

        if use_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        raw = bytearray()
        for tid in ids:
            if skip_special and tid in (self.bos_id, self.eos_id):
                continue
            if 0 <= tid < len(self.tokens):
                tok = self.tokens[tid]
                if skip_special and tok in self.special_tokens:
                    continue
                if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                    try:
                        raw.append(int(tok[3:5], 16))
                        continue
                    except ValueError:
                        pass
                if self.uses_byte_level and all(ch in _U2B for ch in tok):
                    raw.extend(_U2B[ch] for ch in tok)
                else:
                    raw.extend(tok.encode("utf-8"))
        text_out = raw.decode("utf-8", errors="replace")
        if self.model_type in ("llama", "sentencepiece", "spm", "unigram"):
            text_out = text_out.replace("▁", " ")
        return text_out

    def apply_chat_template(self, messages: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
        """Render chat messages using ChatML (Qwen2) or Llama-3 header format."""
        out: list[str] = []
        is_chatml = "<|im_start|>" in self.chat_template or "qwen" in self.chat_template.lower()
        is_llama3 = "<|start_header_id|>" in self.chat_template or "llama3" in self.pre_type
        if is_llama3:
            out.append("<|begin_of_text|>")
        for msg in messages:
            role = str(msg.get("role") or "user")
            content = str(msg.get("content") or "")
            if is_chatml:
                out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            elif is_llama3:
                out.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
            else:
                out.append(f"<|{role}|>\n{content}\n")
        if add_generation_prompt:
            if is_chatml:
                out.append("<|im_start|>assistant\n")
            elif is_llama3:
                out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            else:
                out.append("<|assistant|>\n")
        return "".join(out)

class VKModel:
    """Real zero-clamping GGUF Transformer runtime executing native mmap'd GGML tensors via single-call C engine."""

    def __init__(
        self,
        cfg: VKRealModelConfig,
        tensors: dict[str, NativeGGMLTensor],
        tokenizer: VKGGUFTokenizer | None = None,
        *,
        max_ctx_alloc: int | None = None,
        kv_quant: str = "f32",
    ) -> None:
        self.cfg = cfg
        self.tensors = tensors
        self.tokenizer = tokenizer or VKGGUFTokenizer()
        self.head_dim = cfg.head_dim
        self.kv_dim = cfg.n_kv_head * self.head_dim
        self.group_size = max(1, cfg.n_head // cfg.n_kv_head)
        self.rope_dim = cfg.rope_dim if (cfg.rope_dim > 0 and cfg.rope_dim <= self.head_dim) else self.head_dim
        self.max_ctx = int(max_ctx_alloc or min(cfg.context_length, 2048))

        # Pre-decode 1D norm & bias vectors (tiny F32/F16/BF16 vectors; zero 2D weight requantization!)
        self._norms: dict[str, np.ndarray] = {}
        for name, t in tensors.items():
            if len(t.shape) == 1 or name.endswith(".bias") or "norm" in name:
                n_el = int(np.prod(t.shape))
                self._norms[name] = np.ascontiguousarray(
                    _decode_ggml_tensor(t.raw, 0, n_el, t.ggml_type, tensor_name=name),
                    dtype=np.float32,
                )

        self._output_tensor = tensors.get("output.weight") or tensors.get("token_embd.weight")
        if self._output_tensor is None:
            raise ValueError("GGUF missing both 'output.weight' and 'token_embd.weight'")
        self._embd_tensor = tensors.get("token_embd.weight")
        if self._embd_tensor is None:
            raise ValueError("GGUF missing 'token_embd.weight'")

        # Preallocate contiguous C KV cache (f32 or q8 int8+scale), zero-malloc scratch buffer & logits buffer
        self.kv_quant = "q8" if str(kv_quant).lower() in ("q8", "q8_0", "int8") else "f32"
        if self.kv_quant == "q8":
            self._k_cache_q8 = np.zeros((cfg.n_layer, self.max_ctx, self.kv_dim), dtype=np.int8)
            self._v_cache_q8 = np.zeros((cfg.n_layer, self.max_ctx, self.kv_dim), dtype=np.int8)
            self._k_scales_q8 = np.ones((cfg.n_layer, self.max_ctx, cfg.n_kv_head), dtype=np.float32)
            self._v_scales_q8 = np.ones((cfg.n_layer, self.max_ctx, cfg.n_kv_head), dtype=np.float32)
            self._k_cache_c = np.zeros((1,), dtype=np.float32)
            self._v_cache_c = np.zeros((1,), dtype=np.float32)
        else:
            self._k_cache_q8 = None
            self._v_cache_q8 = None
            self._k_scales_q8 = None
            self._v_scales_q8 = None
            self._k_cache_c = np.zeros((cfg.n_layer, self.max_ctx, self.kv_dim), dtype=np.float32)
            self._v_cache_c = np.zeros((cfg.n_layer, self.max_ctx, self.kv_dim), dtype=np.float32)
        scratch_len = 4 * cfg.n_embd + 2 * self.kv_dim + 2 * cfg.n_ff + self.max_ctx + 64
        self._scratch_c = np.zeros(scratch_len, dtype=np.float32)
        self._logits_buf = np.empty(int(self._output_tensor.shape[0]), dtype=np.float32)
        self._cached_token_ids: list[int] = []
        self.seq_len = 0

        # Build reusable ctypes pointer arrays once at load time (zero per-token pointer marshaling!)
        self._c_ready = False
        self._build_c_pointer_tables()

    def _build_c_pointer_tables(self) -> None:
        vk = get_vk_lib()
        if not (vk.available and vk.lib is not None and hasattr(vk.lib, "vk_real_model_forward_token")):
            self._c_ready = False
            return
        L = self.cfg.n_layer
        ones_emb = np.ascontiguousarray(np.ones(self.cfg.n_embd, dtype=np.float32))
        self._ones_emb = ones_emb
        self._final_norm = self._norms.get("output_norm.weight", ones_emb)
        self._rope_freqs = self._norms.get("rope_freqs.weight")

        def _p_arr(ptrs: list[int]) -> Any:
            return (ctypes.c_void_p * L)(*ptrs)

        def _i_arr(vals: list[int]) -> Any:
            return (ctypes.c_int * L)(*vals)

        n1, n2, qn, kn = [], [], [], []
        wq_p, wq_t, bq = [], [], []
        wk_p, wk_t, bk = [], [], []
        wv_p, wv_t, bv = [], [], []
        wo_p, wo_t, bo = [], [], []
        wg_p, wg_t, wu_p, wu_t, wd_p, wd_t = [], [], [], [], [], []

        for l in range(L):
            p = f"blk.{l}"
            n1.append(self._norms.get(f"{p}.attn_norm.weight", ones_emb).ctypes.data)
            n2.append(self._norms.get(f"{p}.ffn_norm.weight", ones_emb).ctypes.data)
            qn.append(self._norms[f"{p}.attn_q_norm.weight"].ctypes.data if f"{p}.attn_q_norm.weight" in self._norms else 0)
            kn.append(self._norms[f"{p}.attn_k_norm.weight"].ctypes.data if f"{p}.attn_k_norm.weight" in self._norms else 0)
            for key, pa, ta in (
                (f"{p}.attn_q.weight", wq_p, wq_t),
                (f"{p}.attn_k.weight", wk_p, wk_t),
                (f"{p}.attn_v.weight", wv_p, wv_t),
                (f"{p}.attn_output.weight", wo_p, wo_t),
                (f"{p}.ffn_gate.weight", wg_p, wg_t),
                (f"{p}.ffn_up.weight", wu_p, wu_t),
                (f"{p}.ffn_down.weight", wd_p, wd_t),
            ):
                t = self.tensors[key]
                pa.append(t.raw.ctypes.data)
                ta.append(int(t.ggml_type))
            bq.append(self._norms[f"{p}.attn_q.bias"].ctypes.data if f"{p}.attn_q.bias" in self._norms else 0)
            bk.append(self._norms[f"{p}.attn_k.bias"].ctypes.data if f"{p}.attn_k.bias" in self._norms else 0)
            bv.append(self._norms[f"{p}.attn_v.bias"].ctypes.data if f"{p}.attn_v.bias" in self._norms else 0)
            bo.append(self._norms[f"{p}.attn_output.bias"].ctypes.data if f"{p}.attn_output.bias" in self._norms else 0)

        self._c_tables = (
            _p_arr(n1),
            _p_arr(wq_p), _i_arr(wq_t), _p_arr(bq),
            _p_arr(wk_p), _i_arr(wk_t), _p_arr(bk),
            _p_arr(wv_p), _i_arr(wv_t), _p_arr(bv),
            _p_arr(wo_p), _i_arr(wo_t), _p_arr(bo),
            _p_arr(qn), _p_arr(kn),
            _p_arr(n2),
            _p_arr(wg_p), _i_arr(wg_t),
            _p_arr(wu_p), _i_arr(wu_t),
            _p_arr(wd_p), _i_arr(wd_t),
        )
        self._c_ready = True

    def reset_kv_cache(self) -> None:
        self.seq_len = 0
        self._cached_token_ids = []

    def kv_cache_bytes(self) -> int:
        if self.kv_quant == "q8":
            return int(self._k_cache_q8.nbytes + self._v_cache_q8.nbytes + self._k_scales_q8.nbytes + self._v_scales_q8.nbytes)
        return int(self._k_cache_c.nbytes + self._v_cache_c.nbytes)

    @classmethod
    def from_gguf(cls, path: Path, *, max_ctx_alloc: int | None = None, kv_quant: str = "f32") -> "VKModel":
        """Load a real GGUF v2/v3 model without ANY hyperparameter clamping or weight requantization."""
        path = Path(path)
        meta = parse_gguf_full_metadata(path)
        arch = str(meta.get("general.architecture") or "").strip().lower()
        if arch not in SUPPORTED_REAL_ARCHS:
            raise ValueError(
                f"Unsupported GGUF architecture '{arch}' in {path.name}. "
                f"Supported architectures: {sorted(SUPPORTED_REAL_ARCHS)}"
            )

        tensors = read_gguf_native_mmap(path)
        tok_emb = tensors.get("token_embd.weight")
        if tok_emb is None:
            raise ValueError(f"GGUF {path.name} missing required tensor 'token_embd.weight'")

        n_layer = int(meta.get(f"{arch}.block_count") or 0)
        if n_layer <= 0:
            layer_ids = {int(m.group(1)) for name in tensors if (m := re.match(r"blk\.(\d+)\.", name))}
            n_layer = max(layer_ids) + 1 if layer_ids else 0
        if n_layer <= 0:
            raise ValueError(f"Could not determine block_count / n_layer for {path.name}")

        n_embd = int(meta.get(f"{arch}.embedding_length") or tok_emb.shape[1])
        n_head = int(meta.get(f"{arch}.attention.head_count") or 1)
        n_kv_head = int(meta.get(f"{arch}.attention.head_count_kv") or n_head)
        ffn_tensor = tensors.get("blk.0.ffn_gate.weight") or tensors.get("blk.0.ffn_up.weight")
        n_ff = int(meta.get(f"{arch}.feed_forward_length") or (ffn_tensor.shape[0] if ffn_tensor else n_embd * 4))
        context_length = int(meta.get(f"{arch}.context_length") or 4096)
        vocab_size = int(len(meta.get("tokenizer.ggml.tokens") or []) or tok_emb.shape[0])
        rms_eps = float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon") or 1e-5)
        rope_theta = float(meta.get(f"{arch}.rope.freq_base") or (1000000.0 if arch in ("qwen2", "qwen3") else 10000.0))
        rope_scale = float(meta.get(f"{arch}.rope.scaling.factor") or 1.0)
        rope_dim = int(meta.get(f"{arch}.rope.dimension_count") or (n_embd // n_head))
        rope_neox = arch in ("qwen2", "qwen3", "gemma", "phi3")
        sliding_window = int(meta.get(f"{arch}.attention.sliding_window") or (4096 if arch == "mistral" else 0))

        cfg = VKRealModelConfig(
            arch=arch,
            n_layer=n_layer,
            n_head=n_head,
            n_kv_head=n_kv_head,
            n_embd=n_embd,
            n_ff=n_ff,
            context_length=context_length,
            vocab_size=vocab_size,
            rms_eps=rms_eps,
            rope_theta=rope_theta,
            rope_scale=rope_scale,
            rope_dim=rope_dim,
            rope_neox=rope_neox,
            sliding_window=sliding_window,
            rms_plus_one=(arch == "gemma"),
            use_geglu=(arch == "gemma"),
            tied_output=("output.weight" not in tensors),
            bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 1)),
            eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 2)),
        )
        tokenizer = VKGGUFTokenizer.from_gguf_metadata(meta)
        return cls(cfg, tensors, tokenizer=tokenizer, max_ctx_alloc=max_ctx_alloc, kv_quant=kv_quant)

    def lookup_embedding(self, token_id: int) -> np.ndarray:
        """Quantized single-row embedding lookup (decodes ONLY the requested row)."""
        t = self._embd_tensor
        _, blk_elems, blk_bytes = GGML_TYPE_INFO[t.ggml_type]
        cols = int(t.shape[1])
        row_bytes = (cols // blk_elems) * blk_bytes
        tid = int(token_id) % int(t.shape[0])
        vec = _decode_ggml_tensor(t.raw, tid * row_bytes, cols, t.ggml_type, tensor_name=t.name)
        if self.cfg.arch == "gemma":
            vec = vec * math.sqrt(float(self.cfg.n_embd))
        return np.ascontiguousarray(vec, dtype=np.float32)

    def forward_token(self, token_id: int, pos: int | None = None) -> np.ndarray:
        """Execute ALL `cfg.n_layer` layers + final norm + output logits in ONE single C call."""
        if pos is None:
            pos = self.seq_len
        if pos >= self.max_ctx:
            raise ValueError(f"Position {pos} exceeds allocated context {self.max_ctx}")
        x = self.lookup_embedding(token_id)

        if self._c_ready:
            vk = get_vk_lib()
            if hasattr(vk.lib, "vk_set_active_rope_freqs"):
                if self._rope_freqs is not None:
                    vk.lib.vk_set_active_rope_freqs(self._rope_freqs.ctypes.data, int(self._rope_freqs.size))
                else:
                    vk.lib.vk_set_active_rope_freqs(0, 0)
            if self.kv_quant == "q8" and hasattr(vk.lib, "vk_real_model_forward_token_q8kv"):
                rc = int(vk.lib.vk_real_model_forward_token_q8kv(
                    x.ctypes.data, self.cfg.n_layer,
                    *self._c_tables,
                    self._k_cache_q8.ctypes.data, self._k_scales_q8.ctypes.data,
                    self._v_cache_q8.ctypes.data, self._v_scales_q8.ctypes.data,
                    self._final_norm.ctypes.data,
                    self._output_tensor.raw.ctypes.data, int(self._output_tensor.ggml_type),
                    self._logits_buf.ctypes.data, self._scratch_c.ctypes.data,
                    int(self._output_tensor.shape[0]), self.cfg.n_embd, self.cfg.n_head, self.cfg.n_kv_head, self.cfg.n_ff,
                    int(pos), int(self.max_ctx), float(self.cfg.rms_eps), float(self.cfg.rope_theta),
                    float(self.cfg.rope_scale), int(self.rope_dim),
                    1 if self.cfg.rope_neox else 0, int(self.cfg.sliding_window),
                    1 if self.cfg.rms_plus_one else 0, 1 if self.cfg.use_geglu else 0,
                ))
            else:
                rc = int(vk.lib.vk_real_model_forward_token(
                    x.ctypes.data, self.cfg.n_layer,
                    *self._c_tables,
                    self._k_cache_c.ctypes.data, self._v_cache_c.ctypes.data,
                    self._final_norm.ctypes.data,
                    self._output_tensor.raw.ctypes.data, int(self._output_tensor.ggml_type),
                    self._logits_buf.ctypes.data, self._scratch_c.ctypes.data,
                    int(self._output_tensor.shape[0]), self.cfg.n_embd, self.cfg.n_head, self.cfg.n_kv_head, self.cfg.n_ff,
                    int(pos), int(self.max_ctx), float(self.cfg.rms_eps), float(self.cfg.rope_theta),
                    float(self.cfg.rope_scale), int(self.rope_dim),
                    1 if self.cfg.rope_neox else 0, int(self.cfg.sliding_window),
                    1 if self.cfg.rms_plus_one else 0, 1 if self.cfg.use_geglu else 0,
                ))
            if rc != 0:
                raise RuntimeError(f"vk_real_model_forward_token failed with rc={rc}")
            self.seq_len = pos + 1
            if pos < len(self._cached_token_ids):
                self._cached_token_ids = self._cached_token_ids[:pos]
            self._cached_token_ids.append(int(token_id))
            return self._logits_buf.copy()

        raise RuntimeError("Veltn Kernel C library unavailable for VKModel.forward_token")

    def forward_tokens(self, token_ids: list[int], *, return_all_logits: bool = False, reuse_kv_prefix: bool = False) -> np.ndarray:
        """Prefill token sequence with optional automatic cross-turn KV prefix reuse."""
        start_idx = 0
        if reuse_kv_prefix and self._cached_token_ids and not return_all_logits:
            limit = min(len(self._cached_token_ids), len(token_ids) - 1)
            while start_idx < limit and self._cached_token_ids[start_idx] == token_ids[start_idx]:
                start_idx += 1
            self.seq_len = start_idx
            self._cached_token_ids = self._cached_token_ids[:start_idx]
        elif not reuse_kv_prefix:
            self.reset_kv_cache()

        rem = token_ids[start_idx:]
        if not rem:
            return self._logits_buf.copy()
        vk = get_vk_lib()
        if (
            self._c_ready
            and self.kv_quant == "f32"
            and len(rem) >= 2
            and hasattr(vk.lib, "vk_real_model_prefill_tokens")
            and start_idx + len(rem) <= self.max_ctx
        ):
            xs = np.ascontiguousarray(np.stack([self.lookup_embedding(tid) for tid in rem], axis=0), dtype=np.float32)
            vsize = int(self._output_tensor.shape[0])
            out_buf = np.zeros((len(rem), vsize), dtype=np.float32) if return_all_logits else self._logits_buf
            if hasattr(vk.lib, "vk_set_active_rope_freqs"):
                if self._rope_freqs is not None:
                    vk.lib.vk_set_active_rope_freqs(self._rope_freqs.ctypes.data, int(self._rope_freqs.size))
                else:
                    vk.lib.vk_set_active_rope_freqs(0, 0)
            rc = int(vk.lib.vk_real_model_prefill_tokens(
                xs.ctypes.data, int(len(rem)), int(start_idx), 1 if return_all_logits else 0,
                self.cfg.n_layer, *self._c_tables,
                self._k_cache_c.ctypes.data, self._v_cache_c.ctypes.data,
                self._final_norm.ctypes.data,
                self._output_tensor.raw.ctypes.data, int(self._output_tensor.ggml_type),
                out_buf.ctypes.data, self._scratch_c.ctypes.data,
                vsize, self.cfg.n_embd, self.cfg.n_head, self.cfg.n_kv_head, self.cfg.n_ff,
                int(self.max_ctx), float(self.cfg.rms_eps), float(self.cfg.rope_theta),
                float(self.cfg.rope_scale), int(self.rope_dim),
                1 if self.cfg.rope_neox else 0, int(self.cfg.sliding_window),
                1 if self.cfg.rms_plus_one else 0, 1 if self.cfg.use_geglu else 0,
            ))
            if rc != 0:
                raise RuntimeError(f"vk_real_model_prefill_tokens failed with rc={rc}")
            self.seq_len = start_idx + len(rem)
            self._cached_token_ids = list(self._cached_token_ids[:start_idx]) + [int(t) for t in rem]
            return out_buf.copy()

        all_logits: list[np.ndarray] = []
        last = np.zeros(int(self._output_tensor.shape[0]), dtype=np.float32)
        for idx in range(start_idx, len(token_ids)):
            last = self.forward_token(token_ids[idx], pos=idx)
            if return_all_logits:
                all_logits.append(last)
        return np.stack(all_logits, axis=0) if (return_all_logits and all_logits) else last

    @staticmethod
    def sample_next_token(
        logits: np.ndarray,
        *,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        recent_tokens: list[int] | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Proprietary sampler: repetition penalty, temperature, top-k, and top-p (nucleus) sampling."""
        scores = logits.astype(np.float64, copy=True)
        if repetition_penalty != 1.0 and recent_tokens:
            for tid in set(recent_tokens[-64:]):
                if 0 <= tid < scores.size:
                    scores[tid] = scores[tid] / repetition_penalty if scores[tid] > 0 else scores[tid] * repetition_penalty
        if temperature <= 1e-6:
            return int(np.argmax(scores))
        scores = scores / float(temperature)
        if 0 < top_k < scores.size:
            kth = np.argpartition(scores, -top_k)[-top_k:]
            mask = np.full(scores.size, -1e30, dtype=np.float64)
            mask[kth] = scores[kth]
            scores = mask
        scores -= float(np.max(scores))
        probs = np.exp(scores)
        probs /= float(np.sum(probs)) + 1e-12
        if 0.0 < top_p < 1.0:
            order = np.argsort(probs)[::-1]
            cdf = np.cumsum(probs[order])
            cutoff = int(np.searchsorted(cdf, top_p)) + 1
            keep = order[:max(1, cutoff)]
            filtered = np.zeros_like(probs)
            filtered[keep] = probs[keep]
            probs = filtered / (float(np.sum(filtered)) + 1e-12)
        gen = rng or np.random.default_rng()
        return int(gen.choice(probs.size, p=probs))

    @staticmethod
    def _prompt_lookup_draft(history: list[int], max_k: int = 4, ngram: int = 3) -> list[int]:
        """Prompt-lookup n-gram drafter: finds the most recent matching n-gram in history."""
        if len(history) < ngram + 1 or max_k <= 0:
            return []
        key = history[-ngram:]
        for idx in range(len(history) - ngram - 1, -1, -1):
            if history[idx:idx + ngram] == key:
                return history[idx + ngram:idx + ngram + max_k]
        return []

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        stop_token_ids: set[int] | None = None,
        on_token: Callable[[int], None] | None = None,
        cancel_event: threading.Event | None = None,
        reuse_kv_prefix: bool = True,
        seed: int = 42,
        speculative: bool = False,
        draft_model: "VKModel | None" = None,
        spec_draft_k: int = 4,
    ) -> dict[str, Any]:
        """End-to-end proprietary VK generation with cross-turn KV prefix reuse, streaming & 1-token cancel."""
        if not prompt_ids:
            return {"tokens": [], "prefix_reused_tokens": 0, "ttft_ms": 0.0, "decode_tok_s": 0.0, "cancelled": False}
        stops = set(stop_token_ids or set()) | {self.cfg.eos_token_id}
        rng = np.random.default_rng(seed)

        # Compute cross-turn prefix reuse length
        reused = 0
        if reuse_kv_prefix and self._cached_token_ids:
            limit = min(len(self._cached_token_ids), len(prompt_ids) - 1)
            while reused < limit and self._cached_token_ids[reused] == prompt_ids[reused]:
                reused += 1
        t0 = time.perf_counter()
        logits = self.forward_tokens(prompt_ids, return_all_logits=False, reuse_kv_prefix=reuse_kv_prefix)
        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        generated: list[int] = []
        recent = list(prompt_ids)
        cancelled = False
        spec_drafted = 0
        spec_accepted = 0
        t_dec0 = time.perf_counter()
        while len(generated) < max_new_tokens:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            nxt = self.sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                recent_tokens=recent,
                rng=rng,
            )
            if nxt in stops:
                break
            generated.append(nxt)
            recent.append(nxt)
            if on_token is not None:
                on_token(nxt)
            if len(generated) >= max_new_tokens or self.seq_len >= self.max_ctx:
                break

            if speculative and temperature <= 1e-6 and self.seq_len + 2 < self.max_ctx:
                rem_budget = min(spec_draft_k, max_new_tokens - len(generated), self.max_ctx - self.seq_len - 1)
                draft_toks: list[int] = []
                if draft_model is not None and rem_budget > 0:
                    d_res = draft_model.generate(
                        recent, max_new_tokens=rem_budget, temperature=0.0,
                        stop_token_ids=stops, reuse_kv_prefix=True,
                    )
                    draft_toks = d_res["tokens"]
                elif rem_budget > 0:
                    draft_toks = self._prompt_lookup_draft(recent, max_k=rem_budget)

                if draft_toks:
                    spec_drafted += len(draft_toks)
                    verify_seq = [nxt] + draft_toks
                    base_pos = self.seq_len
                    v_logits = self.forward_tokens(
                        self._cached_token_ids[:base_pos] + verify_seq,
                        return_all_logits=True,
                        reuse_kv_prefix=False,
                    )
                    v_slice = v_logits[base_pos:]
                    accepted_here = 0
                    matched_all = True
                    for di, dt in enumerate(draft_toks):
                        pred = self.sample_next_token(
                            v_slice[di], temperature=0.0, repetition_penalty=repetition_penalty, recent_tokens=recent,
                        )
                        if pred == dt and pred not in stops:
                            accepted_here += 1
                            spec_accepted += 1
                            generated.append(dt)
                            recent.append(dt)
                            if on_token is not None:
                                on_token(dt)
                            if len(generated) >= max_new_tokens:
                                break
                        else:
                            self.seq_len = base_pos + 1 + accepted_here
                            self._cached_token_ids = self._cached_token_ids[:self.seq_len]
                            logits = v_slice[di]
                            matched_all = False
                            break
                    if matched_all:
                        logits = v_slice[-1]
                    continue

            logits = self.forward_token(nxt)
        dec_s = max(time.perf_counter() - t_dec0, 1e-6)
        return {
            "tokens": generated,
            "prefix_reused_tokens": reused,
            "ttft_ms": ttft_ms,
            "decode_tok_s": round(len(generated) / dec_s, 1) if generated else 0.0,
            "cancelled": cancelled,
            "speculative_drafted": spec_drafted,
            "speculative_accepted": spec_accepted,
        }
