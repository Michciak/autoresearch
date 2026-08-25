# AGENTS.md

## Cursor Cloud specific instructions

This repo (`autoresearch`) is a single-file LLM pretraining harness. Standard setup/run
commands live in `README.md` (Quick start): `uv sync`, `uv run prepare.py`, `uv run train.py`.
Notes below are the non-obvious caveats for working in a Cursor Cloud VM.

### GPU requirement (most important caveat)
- `train.py` requires an NVIDIA GPU + CUDA. It calls `torch.cuda.get_device_capability()` at
  import time and loads GPU-only FlashAttention-3 kernels, and the dataloader/eval allocate
  `device="cuda"` tensors. There is no CPU/MPS fallback.
- The default Cursor Cloud VM has no GPU, so `uv run train.py` fails immediately with
  `RuntimeError: Found no NVIDIA driver on your system`. This is expected here, not a setup bug.
- Everything except the actual training run works CPU-only: `uv sync`, importing `torch`, and
  the full `prepare.py` data-prep + tokenizer-training pipeline.
- To run `train.py` end-to-end you need a VM/host with an NVIDIA GPU (README is tested on H100).

### Package manager / PATH
- Uses `uv`. The binary lives at `~/.local/bin/uv`; add `~/.local/bin` to PATH (or call it by
  full path) if `uv` is not found in a fresh shell. The venv is created at `.venv` by `uv sync`.
- Dependencies pin a CUDA 12.8 PyTorch build (`torch==2.9.1+cu128`) from an explicit index in
  `pyproject.toml`; this installs fine on a CPU-only box, it just can't use a GPU.

### Data prep (`prepare.py`)
- Downloads dataset shards from `huggingface.co` (public, no token) and trains a BPE tokenizer.
  Requires outbound internet during this step only.
- Caches to `~/.cache/autoresearch/` (data shards + tokenizer). It is idempotent: existing
  shards/tokenizer are skipped on re-run. Because this cache persists in the VM snapshot, it
  normally does not need to be re-run by later agents.
- Use `--num-shards N` to control download size (needs >=2 shards total; default is 10 train +
  1 pinned val). A small value like `--num-shards 2` is enough to train the tokenizer quickly.

### Tests / lint / build
- There are no automated tests, linter config, or build step in this repo. The end-to-end
  "does it work" check is `prepare.py` (CPU-ok) followed by a `train.py` run (needs a GPU).
