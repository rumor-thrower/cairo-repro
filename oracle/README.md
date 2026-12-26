# Oracles from the official CAIRO code

`generate_oracle.py` runs the official functions (`rgbeing/CAIRO` at `aedbce8`)
on small hand-made inputs and writes the results to `oracle/data/`. The package
tests read these files. The package never imports the official code.

## Environment (separate from the package)

The package environment is `.venv` (`requirements-dev.txt`). The oracle
environment is separate because the official code and BGE-M3 need pinned
versions that conflict with the package.

```bash
uv venv -p 3.11 /path/to/oracle_venv
VIRTUAL_ENV=/path/to/oracle_venv uv pip install \
  --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
VIRTUAL_ENV=/path/to/oracle_venv uv pip install \
  -r /path/to/CAIRO/requirements.txt \
  transformers==4.44.2 datasets==3.0.1 huggingface_hub==0.25.2 peft==0.13.2
```

Check the versions printed by `meta.json` after a run.

## Regenerate

```bash
git clone https://github.com/rgbeing/CAIRO.git /path/to/CAIRO
git -C /path/to/CAIRO checkout aedbce8
/path/to/oracle_venv/bin/python oracle/generate_oracle.py \
  --official /path/to/CAIRO --out oracle/data
```

## Files

| File | Official function | What it checks |
|---|---|---|
| `metrics.json` | `reranking/metrics.py` (`ndcg_at_k`, `recall_at_k`, `compute_metrics`) | nDCG and Recall at K = 5, 10, 20 |
| `rank_subjectives.json` | `refinement/construct_history.py` (`rank_subjectives`) | trait order under dot and cosine similarity |
| `adafs.npz` | `profiler/AdaFS/model.py` (`AdaFS_hard`, eval mode, controller on) | fixed weights (`state/*`), input, scores, top-4 mask |
| `bge_dense.npz` | `BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)` (`profiler/main.py`) | dense vectors of 8 fixed texts (fp32: fp16 is off on CPU) |
| `meta.json` | — | library versions and file list |

`adafs.npz` holds the full state dict, so the package can load the same
weights and check the forward pass without the official code.

## BGE-M3 embedder

`cairo_repro.embedding.BGEM3Embedder` wraps `BGEM3FlagModel` and fits the
`TextEncoder` protocol, so it can replace `HashEncoder` in `run_profiler`.
It needs `pip install -r requirements-embed.txt` and the `BAAI/bge-m3` weights.

```python
from cairo_repro.encoding.embedding import BGEM3Embedder

encoder = BGEM3Embedder()  # use_fp16=False; pass True on CUDA like the official code
vecs = encoder.encode(["text"], batch_size=24, max_length=2048)["dense_vecs"]
```

`tests/encoding/test_bge_embedder.py` skips in the package environment. Run it in the
oracle environment, which has `FlagEmbedding`:

```bash
HF_HUB_OFFLINE=1 /path/to/oracle_venv/bin/python -m pytest -s -p no:cacheprovider tests/encoding/test_bge_embedder.py
```

To regenerate only `bge_dense.npz`, call `write_bge_embeddings` alone and add
the file to `meta.json` by hand, so the other oracle files stay unchanged.
