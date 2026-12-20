"""Generate oracle files from the official CAIRO code (rgbeing/CAIRO).

Run this in the oracle environment only (official dependencies + pinned
versions, see oracle/README.md). The package never imports the official code;
it only reads the files written here.

Usage:
    python oracle/generate_oracle.py --official PATH/TO/CAIRO --out oracle/data

Oracles are per function, because the official pipeline needs LLM-made
extraction outputs and cannot run offline (see the design doc, section 7).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


def load_official(official: Path) -> None:
    """Make the official package importable without changing its files."""
    sys.path.insert(0, str(official))


def write_metrics(out: Path) -> None:
    from reranking.metrics import compute_metrics, ndcg_at_k, recall_at_k

    ranks = [1, 2, 3, 5, 6, 10, 11, 20, 21, 50]
    ks = [5, 10, 20]
    oracle = {
        "ranks": ranks,
        "ks": ks,
        "per_rank": [
            {
                "rank": r,
                "ndcg": {str(k): ndcg_at_k(r, k) for k in ks},
                "recall": {str(k): recall_at_k(r, k) for k in ks},
            }
            for r in ranks
        ],
        "averages": compute_metrics(ranks, ks=tuple(ks)),
    }
    (out / "metrics.json").write_text(json.dumps(oracle, indent=2))


def write_rank_subjectives(out: Path) -> None:
    from refinement.construct_history import rank_subjectives

    # Tiny hand-made table: 4 traits for item "B0A", 1 user, 3-dim embeddings.
    subj = pd.DataFrame(
        [
            {
                "parent_asin": "B0A",
                "ID": "t1",
                "name": "a",
                "description": "x",
                "embedding": [0.1, 0.9, 0.0],
            },
            {
                "parent_asin": "B0A",
                "ID": "t2",
                "name": "b",
                "description": "y",
                "embedding": [0.9, 0.1, 0.2],
            },
            {
                "parent_asin": "B0A",
                "ID": "t3",
                "name": "c",
                "description": "z",
                "embedding": [0.3, 0.3, 0.3],
            },
            {
                "parent_asin": "B0B",
                "ID": "t4",
                "name": "d",
                "description": "w",
                "embedding": [1.0, 0.0, 0.0],
            },
        ]
    )
    user = pd.DataFrame([{"user_id": "U1", "embedding": [1.0, 0.5, 0.0]}])
    result = {
        "dot": [r["ID"] for r in rank_subjectives(subj, user, "U1", "B0A", "dot")],
        "cosine": [
            r["ID"] for r in rank_subjectives(subj, user, "U1", "B0A", "cosine")
        ],
    }
    (out / "rank_subjectives.json").write_text(json.dumps(result, indent=2))


def write_adafs(out: Path) -> None:
    from profiler.AdaFS.model import AdaFS_hard

    torch.manual_seed(0)
    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    num_vec, vec_dim, embed_dim = 6, 5, 16
    model = AdaFS_hard(
        args,
        categorical_features=[],
        vector_features=[f"v{i}" for i in range(num_vec)],
        categorical_field_dims=[],
        vector_input_dim=vec_dim,
        embed_dim=embed_dim,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    model.stage = 1  # controller on: top-k mask is applied
    model.eval()  # BatchNorm and dropout use fixed statistics

    gen = torch.Generator().manual_seed(1)
    x = torch.randn(4, num_vec, vec_dim, generator=gen)
    with torch.no_grad():
        scores, mask = model(vec_field=x)

    arrays = {f"state/{k}": v.detach().numpy() for k, v in model.state_dict().items()}
    arrays["input"] = x.numpy()
    arrays["scores"] = scores.numpy()
    arrays["mask"] = mask.numpy()
    np.savez(out / "adafs.npz", **arrays)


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

    meta = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": "cpu",
        "files": sorted(p.name for p in args.out.iterdir() if p.name != "meta.json"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(meta['files'])} files to {args.out}")


if __name__ == "__main__":
    main()
