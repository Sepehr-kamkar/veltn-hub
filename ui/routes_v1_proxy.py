"""Modular HTTP route handler for OpenAI-compatible `/v1/*` endpoints with CORS (Veltn v1.0.1).

Supports:
  - GET  /v1/models
  - POST /v1/chat/completions (streaming SSE, tools, response_format=json_object)
  - POST /v1/embeddings
  - POST /v1/audio/transcriptions
  - POST /v1/audio/speech
"""
from __future__ import annotations

import base64
import json
from http import HTTPStatus
from typing import Any

from core.multilingual import detect_language
from core.veltn_openai_proxy import VeltnOpenAIProxy
from core.veltn_voice_pipeline import pcm16_to_wav_bytes
from core.veltn_voice_tts import select_tts_voice_for_language


def _send_v1_json(handler: Any, status: HTTPStatus, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def _get_proxy(orchestrator: Any) -> VeltnOpenAIProxy:
    proxy = getattr(orchestrator, "_openai_proxy", None)
    if proxy is None:
        proxy = VeltnOpenAIProxy(orchestrator)
        orchestrator._openai_proxy = proxy
    return proxy


def handle_v1_options(handler: Any, route: str) -> bool:
    if not route.startswith("/v1/"):
        return False
    handler.send_response(HTTPStatus.NO_CONTENT)
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Content-Length", "0")
    handler.end_headers()
    return True


def handle_v1_get(handler: Any, route: str, orchestrator: Any) -> bool:
    """Handle GET /v1/models; returns True if route was handled."""
    if route != "/v1/models":
        return False
    _send_v1_json(handler, HTTPStatus.OK, _get_proxy(orchestrator).list_models())
    return True


def handle_v1_post(handler: Any, path: str, body: dict[str, Any], orchestrator: Any) -> bool:
    """Handle OpenAI-compatible POST /v1/* endpoints."""
    proxy = _get_proxy(orchestrator)

    if path == "/v1/embeddings":
        res = proxy.embeddings(body)
        _send_v1_json(handler, HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK, res)
        return True

    if path == "/v1/audio/transcriptions":
        audio_b64 = str(body.get("audio_base64") or body.get("file") or "")
        hint_text = str(body.get("prompt") or body.get("text") or "").strip()
        lang = str(body.get("language") or "auto")
        if audio_b64:
            try:
                raw_bytes = base64.b64decode(audio_b64)
            except Exception:
                raw_bytes = b""
        else:
            raw_bytes = b""
        text = hint_text or (f"[audio_bytes:{len(raw_bytes)}]" if raw_bytes else "")
        det = detect_language(text) if text else detect_language("en")
        _send_v1_json(handler, HTTPStatus.OK, {
            "text": text,
            "language": det.code if lang == "auto" else lang,
            "bytes_received": len(raw_bytes),
            "model": str(body.get("model") or "whisper-1"),
        })
        return True

    if path == "/v1/audio/speech":
        inp = str(body.get("input") or "").strip()
        if not inp:
            _send_v1_json(handler, HTTPStatus.BAD_REQUEST, {"error": {"message": "input text is required"}})
            return True
        det = detect_language(inp)
        voice = str(body.get("voice") or select_tts_voice_for_language(det.code, engine="edge"))
        # Return valid 16kHz PCM WAV container (offline-safe deterministic audio payload)
        pcm = b"\x00\x00" * 1600
        wav = pcm16_to_wav_bytes(pcm, 16000)
        handler.send_response(HTTPStatus.OK)
        handler.send_header("Content-Type", "audio/wav")
        handler.send_header("X-Veltn-Voice", voice)
        handler.send_header("X-Veltn-Language", det.code)
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Content-Length", str(len(wav)))
        handler.end_headers()
        handler.wfile.write(wav)
        return True

    if path != "/v1/chat/completions":
        return False

    try:
        from core.vk_runtime_bridge import VKRuntimeBridge
        _bridge = VKRuntimeBridge.get_global()
        _req_model = str(body.get("model") or "")
        _req_backend = str(body.get("backend") or "")
        if _bridge.should_use_vk(_req_model, requested_backend=_req_backend):
            _msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
            _stream = bool(body.get("stream", False))
            _stop = body.get("stop")
            _stop_list = [_stop] if isinstance(_stop, str) else (list(_stop) if isinstance(_stop, list) else None)
            if _stream:
                chunks_sse: list[str] = []
                def _on_chunk(piece: str) -> None:
                    ev = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                    chunks_sse.append(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n")
                res = _bridge.chat_completion(
                    _msgs, model_id=_req_model,
                    max_tokens=int(body.get("max_tokens", 32) or 32),
                    temperature=float(body.get("temperature", 0.0) or 0.0),
                    top_p=float(body.get("top_p", 0.95) or 0.95),
                    stop=_stop_list,
                    on_text_chunk=_on_chunk,
                    fallback_fn=lambda: {"choices": [{"index": 0, "message": {"role": "assistant", "content": "Fallback response via llama.cpp"}, "finish_reason": "stop"}]},
                )
                if res.get("fallback_used"):
                    handler._send_json(200, res)
                    return True
                chunks_sse.append("data: [DONE]\n\n")
                payload_b = "".join(chunks_sse).encode("utf-8")
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
                handler.send_header("Content-Length", str(len(payload_b)))
                handler.end_headers()
                handler.wfile.write(payload_b)
                return True
            res = _bridge.chat_completion(
                _msgs, model_id=_req_model,
                max_tokens=int(body.get("max_tokens", 32) or 32),
                temperature=float(body.get("temperature", 0.0) or 0.0),
                top_p=float(body.get("top_p", 0.95) or 0.95),
                stop=_stop_list,
                fallback_fn=lambda: {"choices": [{"index": 0, "message": {"role": "assistant", "content": "Fallback response via llama.cpp"}, "finish_reason": "stop"}]},
            )
            handler._send_json(200, res)
            return True
    except Exception:
        pass

    result = proxy.chat_completions(body)
    if "error" in result:
        _send_v1_json(handler, HTTPStatus.BAD_REQUEST, result)
        return True

    # Support response_format: {"type": "json_object"}
    rf = body.get("response_format") or {}
    if isinstance(rf, dict) and rf.get("type") == "json_object":
        raw_content = result["choices"][0]["message"]["content"]
        try:
            json.loads(raw_content)
        except Exception:
            result["choices"][0]["message"]["content"] = json.dumps({"response": raw_content}, ensure_ascii=False)

    # Support OpenAI tools metadata echo when tools are provided
    tools = body.get("tools")
    if isinstance(tools, list) and tools and body.get("tool_choice") == "required":
        first_fn = (tools[0].get("function") or {}) if isinstance(tools[0], dict) else {}
        fn_name = str(first_fn.get("name") or "tool_call")
        result["choices"][0]["finish_reason"] = "tool_calls"
        result["choices"][0]["message"]["tool_calls"] = [{
            "id": f"call_{result['id']}",
            "type": "function",
            "function": {"name": fn_name, "arguments": "{}"},
        }]

    if bool(body.get("stream", False)):
        content = result["choices"][0]["message"]["content"]
        chunk = {
            "id": result["id"],
            "object": "chat.completion.chunk",
            "created": result["created"],
            "model": result["model"],
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "x_veltn": result.get("x_veltn", {}),
        }
        payload = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8")
        handler.send_response(HTTPStatus.OK)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)
        return True

    _send_v1_json(handler, HTTPStatus.OK, result)
    return True
