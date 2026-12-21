"""Generate oracle files from the official CAIRO code (rgbeing/CAIRO).

Run this in the oracle environment only (official dependencies + pinned
versions, see oracle/README.md). The package never imports the official code;
it only reads the files written here.

Usage:
    python oracle/generate_oracle.py --official PATH/TO/CAIRO --out oracle/data

Oracles are per function, because the official pipeline needs LLM-made
extraction outputs and cannot run offline (see the design doc, section 7).
The writers live in `oracle/writers/`, grouped by area; this module runs them.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from writers.keys import (
    write_extraction,
    write_key_discovery,
)
from writers.model import (
    write_adafs,
    write_adafs_categorical,
    write_evaluation,
    write_train_step,
    write_train_step_categorical,
)
from writers.preprocess import (
    write_bge_embeddings,
    write_categorical,
    write_split,
)
from writers.profiles import (
    write_aspects,
    write_item_profiles,
    write_user_profiles,
)
from writers.ranking import (
    write_ablation,
    write_metrics,
    write_rank_subjectives,
    write_rerank,
    write_selection,
)


def load_official(official: Path) -> None:
    """Make the official package importable without changing its files."""
    sys.path.insert(0, str(official))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    load_official(args.official)
    args.out.mkdir(parents=True, exist_ok=True)

    write_metrics(args.out)
    write_rank_subjectives(args.out)
    write_adafs(args.out)
    write_rerank(args.out, args.official)
    write_extraction(args.out, args.official)
    write_aspects(args.out, args.official)
    write_user_profiles(args.out, args.official)
    write_train_step(args.out, args.official)
    write_categorical(args.out, args.official)
    write_adafs_categorical(args.out, args.official)
    write_train_step_categorical(args.out, args.official)
    write_evaluation(args.out, args.official)
    write_ablation(args.out, args.official)
    write_selection(args.out, args.official)
    write_split(args.out, args.official)
    write_bge_embeddings(args.out)
    write_key_discovery(args.out, args.official)
    write_item_profiles(args.out, args.official)

    meta = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "flagembedding": importlib.metadata.version("FlagEmbedding"),
        "transformers": importlib.metadata.version("transformers"),
        "device": "cpu",
        "files": sorted(p.name for p in args.out.iterdir() if p.name != "meta.json"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(meta['files'])} files to {args.out}")


if __name__ == "__main__":
    main()
