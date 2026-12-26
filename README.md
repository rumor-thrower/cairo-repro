# cairo-repro

Python reimplementation of the CAIRO method from *Profiling What Matters:
Context-Aware Item Profiles from Large-Scale Metadata for LLM Recommenders*
(arXiv:2608.20801, CIKM '26). The official code is
[rgbeing/CAIRO](https://github.com/rgbeing/CAIRO), pinned at commit `aedbce8`.

The goal is behavioral agreement with the official code, not a reproduction of
the paper's tables. The deterministic parts (prompt assembly, response parsing,
data splits, metrics, cosine-based trait selection, the profiler's forward pass)
are checked against values produced by the official functions. LLM-dependent
stages are tested with fake responses. The design and the open decisions are in
[the design doc](docs/superpowers/specs/2026-12-21-cairo-repro-design.md).

## What is implemented

The offline pipeline (`cairo_repro/pipeline/`) runs these stages in order:

1. Split and negative sampling: leave-last-two-out (test = last interaction,
   valid = the one before it).
2. Objective extraction: one LLM call per item, parsed into features.
3. Review aspects, then user profiles.
4. Encoding: numeric categories and text embeddings, with null imputation.
5. AdaFS training (pretrain, then search) and test.
6. Feature selection for the test pairs.

The optional `--discover` step finds keys with LLM-based key discovery and writes
subjective traits per item. Reranking (`cairo_repro/rerank/`) runs once per user
after the profiler. Its candidates are the ground truth plus 19 items drawn from
the top-50 unobserved items of a BPR-MF model.

Refinement is out of scope.

## Layout

| Path | Contents |
|---|---|
| `cairo_repro/data/` | Splits and the interaction dataset |
| `cairo_repro/encoding/` | Categorical bins, text features, embeddings, model inputs |
| `cairo_repro/llm/` | Chat adapter (OpenAI-style client), prompt spans, chunking, replay |
| `cairo_repro/model/` | AdaFS model, training, selection, evaluation, metrics |
| `cairo_repro/profiling/` | Aspects, extraction, key discovery, item and user profiles |
| `cairo_repro/pipeline/` | Wiring of the stages above (`run_profiler`, `run_rerank`) |
| `cairo_repro/rerank/` | BPR-MF candidates, prompt parts, reranking |
| `cairo_repro/output/` | Run artifacts, event log, offline index |
| `cairo_repro/testing/` | Stub LLM client and hash encoder for offline runs |
| `scripts/run_amazon_subset.py` | End-to-end run on an Amazon Reviews 2023 user subset |
| `oracle/` | Generator and stored expected values from the official code |
| `demo/` | Gradio app for the online filter, on a prebuilt index |
| `tests/` | Test suite, mirroring the package layout |

The package does not import the official code, and tests read only the stored
oracle files in `oracle/data/`.

## Setup

Requires Python 3.12 or newer (`ruff` targets `py312`).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

`requirements.txt` holds the runtime dependencies (`torch`, `numpy`, `pandas`,
`scikit-learn`), pinned. `requirements-dev.txt` holds `pytest`, `ruff`,
`pre-commit`, and `mypy`.

Each commit runs ruff (lint and format) and basic file checks. Run them on the
whole repository with `pre-commit run --all-files`. mypy is not enabled; its hook
is commented out in `.pre-commit-config.yaml`.

The BGE-M3 embedder is optional. It needs `pip install -r requirements-embed.txt`
and the `BAAI/bge-m3` weights in the Hugging Face cache.

## Tests

```bash
pytest
```

The suite runs in the package environment and reads only the oracle files. The
BGE-M3 test is skipped there because `FlagEmbedding` is not installed. It runs in
the oracle environment (see below).

`tests/test_no_oracle_literals.py` fails if package code contains oracle values
copied as literals.

## Running on an Amazon subset

The script reads Amazon Reviews 2023 raw files from `--raw`:

```
<raw>/review_categories/Video_Games.jsonl
<raw>/meta_categories/meta_Video_Games.jsonl
```

The data are not in this repository and must not be redistributed.

Offline run with stub LLM and embedder (wiring check only; the numbers are
meaningless):

```bash
PYTHONPATH=. python scripts/run_amazon_subset.py \
  --raw ~/data/amazon2023/raw --users 20 --seed 0 --out /tmp/stub20
```

Real run with the OpenAI API. `--prompts-dir` must point at the official
`prompts/` folder, which is not in this repository:

```bash
export OPENAI_API_KEY=...   # set in your own terminal; never pass it as an argument
PYTHONPATH=. python scripts/run_amazon_subset.py \
  --raw ~/data/amazon2023/raw --users 20 --seed 0 --out /tmp/run20 \
  --llm openai --embedder bge --discover \
  --prompts-dir /path/to/CAIRO/prompts --max-llm-calls 1200
```

Main options:

| Option | Meaning |
|---|---|
| `--users`, `--seed`, `--min-interactions` | User subset (drawn with a fixed seed) |
| `--llm stub\|openai\|replay` | LLM backend. `replay` answers from a recorded log with no API calls |
| `--replay-log` | `llm_calls.jsonl` of an earlier run (with `--llm replay`) |
| `--embedder stub\|bge` | Text embedder. `bge` needs `requirements-embed.txt` |
| `--discover` | Key discovery and subjective traits (needs `--prompts-dir`) |
| `--max-llm-calls` | Cap on total calls across stages (real runs only) |
| `--save-index DIR` | Write the offline index used by the demo |
| `--store-openai-logs` | Keep requests in OpenAI's dashboard logs (off by default) |

Each run writes its artifacts, `events.jsonl`, and `llm_calls.jsonl` to `--out`.

Recorded runs can be replayed without any API calls. A prompt missing from the
log is an error, so a changed template or input is caught:

```bash
PYTHONPATH=. python scripts/run_amazon_subset.py \
  --raw ~/data/amazon2023/raw --users 20 --seed 0 --out /tmp/replay20 \
  --llm replay --replay-log ~/data/amazon2023/subset20_discover/llm_calls.jsonl \
  --embedder bge --discover --prompts-dir /path/to/CAIRO/prompts \
  --save-index demo/index --run-id subset20_discover
```

## Demo (online filter)

The Gradio app in `demo/` reads a prebuilt offline index (`demo/index/`, not
tracked by git). For each user it runs the online filter: AdaFS keeps the
objective features of each item, and the most similar subjective trait is chosen.
It calls no LLM and loads no embedder.

```bash
pip install -r demo/requirements.txt
PYTHONPATH=. python demo/app.py
```

The index contains item metadata derived from Amazon reviews. Keep the demo
private.

## Oracle (official code, separate environment)

`oracle/generate_oracle.py` runs the official functions on small hand-made inputs
and writes the results to `oracle/data/`. It needs a separate environment with
the official code's pinned dependencies, torch CPU, and `FlagEmbedding`. See
[oracle/README.md](oracle/README.md) for setup and the regeneration command.

Stored oracle files cover metrics, trait ranking, AdaFS forward pass and
weights, BGE-M3 dense vectors, and the stages of the run. The official pipeline
cannot run end to end offline, because its profiler reads outputs produced by
LLM calls, so the oracles are per stage.

## Known limits

- **Candidate rule is ours.** The official repository ships finished candidate
  lists but not the BPR-MF training code. The BPR-MF hyperparameters in
  `BPRConfig` are assumptions. Reranking numbers therefore cannot be compared
  with the paper's.
- **Small sample.** The reported runs use the Video Games sample of the official
  repository (100 lines per file), with 20 or 100 users. Their error bars are large.
- **Version gap.** The oracle was verified with `transformers` 4.44.2. The package
  environment uses 4.49.0 (`requirements-embed.txt`).
- **Not implemented:** refinement, the full experiments, paper-table reproduction.
