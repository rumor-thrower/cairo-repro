# CAIRO online filtering demo

Gradio app for the online stage of CAIRO on a prebuilt offline index. `index/` is
written by the offline stage; `app.py` only reads it. No LLM or embedding model runs
in the app.

## Rebuild the index without API calls

The index comes from a recorded run (`llm_calls.jsonl` of the 20-user Video Games
subset, `--discover`, `--embedder bge`). `--llm replay` answers each prompt from that
log, so the offline stage runs again without calls. A prompt missing from the log is an
error. The replayed artifacts match the recorded run byte for byte.

```bash
PYTHONPATH=. python scripts/run_amazon_subset.py \
  --raw ~/data/amazon2023/raw --users 20 --seed 0 --out /tmp/replay20 \
  --llm replay --replay-log ~/data/amazon2023/subset20_discover/llm_calls.jsonl \
  --embedder bge --discover --prompts-dir /tmp/cairo_oracle/official/prompts \
  --save-index demo/index --run-id subset20_discover
```

The embedder needs `requirements-embed.txt` and the cached `BAAI/bge-m3` weights.
The official `prompts/` folder is not in this repository, so the command above
needs your own copy.

## Run locally

```bash
pip install -r demo/requirements.txt   # or the Space's requirements.txt
PYTHONPATH=. python demo/app.py
```

## Publish to the Space

The Space holds the package, `app.py`, `index/`, `requirements.txt` and the Space
`README.md` (front matter). Copy them into a fresh folder and push; the Space history
is not shared with this repository.

## Data

`index/item_meta.jsonl` holds item metadata from Amazon Reviews 2023, and the profile
texts are derived from its reviews. Keep the Space private, as the data are not ours to
redistribute.
