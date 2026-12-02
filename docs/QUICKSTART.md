# Veltn-Core Quick Start

1. **Install**: `pip install -r requirements.txt` (optional voice: `pip install -r requirements-voice.txt`).
2. **Compile Veltn Kernel (optional, automatic fallback)**:
   `gcc -O3 -march=native -shared -fPIC native/veltn_vk_gguf.c -lm -o native/libveltn_vk.so`
3. **Run**: `python -m cli.main --host 127.0.0.1 --port 8787` (or `Start_Veltn.cmd` / `start_veltn.sh` / `docker compose up --build`).
4. **OpenAI Clients**: Point any OpenAI SDK at `http://127.0.0.1:8787/v1`.
5. **Run Benchmarks & Tests**:
   - `python3 -m unittest discover -s tests`
   - `python3 benchmarks/perf_suite.py`
   - `python3 benchmarks/multilingual/run_eval.py`
   - `python3 benchmarks/agent_rag_eval.py`
