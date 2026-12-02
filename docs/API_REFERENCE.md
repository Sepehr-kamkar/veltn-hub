# Veltn-Core OpenAI-Compatible API Reference

- `GET /v1/models` — List available local/configured models.
- `POST /v1/chat/completions` — Chat completions with `stream: true` (SSE), `response_format: {"type": "json_object"}`, and `tools`.
- `POST /v1/embeddings` — Dense vector embeddings.
- `POST /v1/audio/transcriptions` — Multilingual audio transcription endpoint.
- `POST /v1/audio/speech` — Multilingual TTS returning `audio/wav` with `X-Veltn-Voice` and `X-Veltn-Language` headers.
- `POST /api/veltn/settings` & `POST /api/veltn/permissions/preset` — Live `policy_mode` (`open` / `standard`) switching with immediate runtime effect.
