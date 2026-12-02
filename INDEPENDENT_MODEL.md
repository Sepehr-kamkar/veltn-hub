# Train an independent OmniEdge model

Send `/pretrain` from any chat mode with an administrator account. You can also
ask to build an independent GGUF from scratch in OmniEdge maintenance.

## Training host

- When the corpus and converter are present and downloads are enabled, OmniEdge
  can install missing Python packages into its own training environment using
  the CUDA 12.8 PyTorch index and PyPI. Python 3.11 or 3.12 is required for this
  setup. Offline mode uses the already-configured interpreter and packages.
- Put authorized, UTF-8, line-separated training and independent validation
  text in `train.txt` and `validation.txt`. Set `OMNIEDGE_SCRATCH_CORPUS` to their
  folder before starting OmniEdge. With no override, the program looks in
  `model_lab/scratch_corpus` under its data directory, then in `scratch_corpus`
  beside the launcher.
- Set `OMNIEDGE_GGUF_CONVERTER` to the full path to the trusted llama.cpp
  checkout's `convert_hf_to_gguf.py`. The active llama.cpp executable or
  a `llama-cli` of a compatible build must be available.
- Keep the host running. Reissuing the command with the identical corpus resumes
  from the latest saved checkpoint in the same training directory.

The local profile trains a decoder with 24 layers, grouped-query attention,
and a tokenizer learned from the supplied corpus. The default run is 1,000
optimizer steps. Available memory and throughput depend on the training host.
The model folder is `omniedge-independent` under the configured models
directory. The final F16 GGUF is published after finite held-out loss and two
local smoke-generation calls. `verification.json` records the data and file
digests, parameter count, held-out loss and actual outputs. This verifies
standalone loading and generation. Assess answer quality on your own held-out
tasks before selecting the artifact as your active model.
