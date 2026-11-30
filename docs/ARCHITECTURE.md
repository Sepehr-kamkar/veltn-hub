# Veltn-Core Architecture

- **Orchestrator (`core/orchestrator.py`)**: Coordinates policy mode (`open` default, `standard` opt-in), permissions, routing, memory, and inference backends.
- **Veltn Kernel (`native/veltn_vk_gguf.c`, `core/veltn_vk_engine.py`, `core/vk_tokenizer.py`)**: Bounds-checked GGUF parser, multi-script BPE/Unigram tokenizer, zero-copy AVX2 Q8_0 matvec, paged Q8 KV cache, and parity-gated auto-selector (`core/vk_selector.py`).
- **Multilingual Platform (`locales/*.json`, `core/veltn_i18n.py`, `core/multilingual.py`, `core/text_normalizers.py`, `core/rag_multilingual.py`)**: 42 data-driven CLDR locales, 115-language detector, 16 text normalizer plugins, and spaceless-script hybrid BM25+vector RAG.
- **Concurrent HTTP & OpenAI API (`ui/server.py`, `ui/routes_v1_proxy.py`)**: High-backlog `ThreadingHTTPServer` (`request_queue_size=128`) serving UI, voice, agent jobs, and `/v1/*` concurrently without blocking.
