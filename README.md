# A Spectral Rejection Test for Value-Linear Attention Surrogates

Code for the NeurIPS 2026 paper by Blaž Škrlj, Ivan Can Arisoy and Solal Vernier.

## Requirements

Linux or macOS, `rsync`, and NVIDIA GPUs for the full run (24 GB for the 7B/8B models).
[uv](https://docs.astral.sh/uv/) is installed automatically if missing, and the Python
environment is pinned by `uv.lock`. Gated Hugging Face models need `HF_TOKEN` after
accepting their terms.

## Replicate

```bash
make replicate_smoke   # every stage at toy size on CPU, ~10 min
make replicate_all     # full replication, ~88 L4 GPU-hours; rerun to resume
```

Results, tables and figures are written to `runs/full/`. If the paper sources are in
`../paper` (or `PAPER_DIR=/path/to/paper`), the run also rebuilds the PDF and writes
`COMPARISON.md`, which compares every regenerated table with the paper's.
`./replicate.sh --help` lists options for running single stages.

## License

MIT (`LICENSE`).
