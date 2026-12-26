"""Tests for oracle/generate_oracle.py and the committed files in oracle/data.

Three groups, each skipped when its dependencies are missing:
- JSON checks: pure Python, run in any environment.
- NPZ checks: need numpy (the oracle environment).
- Generator checks: need torch, pandas, numpy and the official CAIRO
  checkout. Set CAIRO_OFFICIAL=/path/to/CAIRO (checked out at aedbce8).

Run in the oracle environment:
    CAIRO_OFFICIAL=/path/to/CAIRO /path/to/oracle_venv/bin/python -m pytest oracle/tests
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ORACLE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ORACLE_DIR / "data"
sys.path.insert(0, str(ORACLE_DIR))

# `oracle/data` is not tracked in git. Without it there is nothing to compare.
if not DATA_DIR.is_dir():
    pytest.skip(f"oracle data not present at {DATA_DIR}", allow_module_level=True)


def _load_json(name: str):
    return json.loads((DATA_DIR / name).read_text())


# --- JSON checks: no third-party dependencies -------------------------------


def _expected_ndcg(rank: int, k: int) -> float:
    # Single relevant item: IDCG = 1, so nDCG@k = 1 / log2(rank + 1) inside top-k.
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def _expected_recall(rank: int, k: int) -> float:
    return 1.0 if rank <= k else 0.0


def test_metrics_oracle_matches_definition():
    oracle = _load_json("metrics.json")
    for entry in oracle["per_rank"]:
        for k in oracle["ks"]:
            assert entry["ndcg"][str(k)] == pytest.approx(
                _expected_ndcg(entry["rank"], k)
            )
            assert entry["recall"][str(k)] == pytest.approx(
                _expected_recall(entry["rank"], k)
            )


def test_metrics_averages_are_means_over_ranks():
    oracle = _load_json("metrics.json")
    n = len(oracle["per_rank"])
    for k in oracle["ks"]:
        mean_ndcg = sum(e["ndcg"][str(k)] for e in oracle["per_rank"]) / n
        mean_recall = sum(e["recall"][str(k)] for e in oracle["per_rank"]) / n
        assert oracle["averages"][f"nDCG@{k}"] == pytest.approx(mean_ndcg)
        assert oracle["averages"][f"Recall@{k}"] == pytest.approx(mean_recall)


def test_rank_subjectives_matches_hand_computed_order():
    # User [1, 0.5, 0]. Traits of B0A:
    #   t1 [0.1, 0.9, 0.0]  dot 0.55    cosine 0.543
    #   t2 [0.9, 0.1, 0.2]  dot 0.95    cosine 0.916
    #   t3 [0.3, 0.3, 0.3]  dot 0.45    cosine 0.774
    # Dot order: t2, t1, t3. Cosine order: t2, t3, t1.
    result = _load_json("rank_subjectives.json")
    assert result["dot"] == ["t2", "t1", "t3"]
    assert result["cosine"] == ["t2", "t3", "t1"]


def test_meta_lists_the_files_in_data_dir():
    meta = _load_json("meta.json")
    on_disk = sorted(p.name for p in DATA_DIR.iterdir() if p.name != "meta.json")
    assert sorted(meta["files"]) == on_disk


# --- NPZ checks: need numpy -------------------------------------------------


@pytest.fixture(scope="module")
def adafs():
    np = pytest.importorskip("numpy")
    return np.load(DATA_DIR / "adafs.npz")


def test_adafs_shapes(adafs):
    assert adafs["input"].shape == (4, 6, 5)
    assert adafs["scores"].shape == (4,)
    assert adafs["mask"].shape == (4, 6)


def test_adafs_scores_are_probabilities(adafs):
    np = pytest.importorskip("numpy")
    assert np.all((adafs["scores"] > 0) & (adafs["scores"] < 1))


def test_adafs_mask_keeps_top_k_and_renormalises(adafs):
    np = pytest.importorskip("numpy")
    mask = adafs["mask"]
    # k = 4 of 6 features kept per row; reWeight makes the kept weights sum to 1.
    assert np.all((mask > 0).sum(axis=1) == 4)
    assert np.allclose(mask.sum(axis=1), 1.0, atol=1e-6)


def test_adafs_state_dict_is_stored(adafs):
    state_keys = [k for k in adafs.files if k.startswith("state/")]
    assert len(state_keys) == 40
    assert "state/BN.weight" in state_keys


# --- Generator checks: need the official checkout ---------------------------

CAIRO_OFFICIAL = os.environ.get("CAIRO_OFFICIAL")
needs_official = pytest.mark.skipif(
    not CAIRO_OFFICIAL, reason="set CAIRO_OFFICIAL to the official checkout"
)


@pytest.fixture(scope="module")
def generator():
    pytest.importorskip("torch")
    pytest.importorskip("pandas")
    import generate_oracle

    generate_oracle.load_official(Path(CAIRO_OFFICIAL))
    return generate_oracle


@needs_official
def test_generator_writes_all_committed_files(generator, tmp_path):
    generator.write_metrics(tmp_path)
    generator.write_rank_subjectives(tmp_path)
    generator.write_adafs(tmp_path)
    for name in ("metrics.json", "rank_subjectives.json", "adafs.npz"):
        assert (tmp_path / name).exists()


@needs_official
def test_generator_reproduces_committed_json(generator, tmp_path):
    generator.write_metrics(tmp_path)
    generator.write_rank_subjectives(tmp_path)
    for name in ("metrics.json", "rank_subjectives.json"):
        assert json.loads((tmp_path / name).read_text()) == _load_json(name)


@needs_official
def test_generator_reproduces_committed_adafs(generator, tmp_path):
    np = pytest.importorskip("numpy")
    generator.write_adafs(tmp_path)
    fresh = np.load(tmp_path / "adafs.npz")
    committed = np.load(DATA_DIR / "adafs.npz")
    assert sorted(fresh.files) == sorted(committed.files)
    for name in committed.files:
        assert np.allclose(fresh[name], committed[name], atol=1e-6), name


@needs_official
def test_generator_reproduces_committed_rerank(generator, tmp_path):
    generator.write_rerank(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = json.loads((tmp_path / "rerank.json").read_text())
    assert fresh == _load_json("rerank.json")


@needs_official
def test_generator_reproduces_committed_extraction(generator, tmp_path):
    generator.write_extraction(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = json.loads((tmp_path / "extraction.json").read_text())
    assert fresh == _load_json("extraction.json")


@needs_official
def test_generator_reproduces_committed_aspects(generator, tmp_path):
    generator.write_aspects(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = json.loads((tmp_path / "aspects.json").read_text())
    assert fresh == _load_json("aspects.json")


@needs_official
def test_generator_reproduces_committed_user_profiles(generator, tmp_path):
    generator.write_user_profiles(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = json.loads((tmp_path / "user_profiles.json").read_text())
    assert fresh == _load_json("user_profiles.json")


@needs_official
def test_generator_reproduces_committed_train_step(generator, tmp_path):
    np = pytest.importorskip("numpy")
    generator.write_train_step(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = np.load(tmp_path / "train_step.npz")
    committed = np.load(DATA_DIR / "train_step.npz")
    assert sorted(fresh.files) == sorted(committed.files)
    for name in committed.files:
        assert np.allclose(fresh[name], committed[name], atol=1e-6), name


@needs_official
def test_generator_reproduces_committed_categorical(generator, tmp_path):
    generator.write_categorical(tmp_path, Path(CAIRO_OFFICIAL))
    assert json.loads((tmp_path / "categorical.json").read_text()) == _load_json(
        "categorical.json"
    )


@needs_official
def test_generator_reproduces_committed_adafs_categorical(generator, tmp_path):
    np = pytest.importorskip("numpy")
    generator.write_adafs_categorical(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = np.load(tmp_path / "adafs_cat.npz")
    committed = np.load(DATA_DIR / "adafs_cat.npz")
    assert sorted(fresh.files) == sorted(committed.files)
    for name in committed.files:
        assert np.allclose(fresh[name], committed[name], atol=1e-6), name


@needs_official
def test_generator_reproduces_committed_train_step_categorical(generator, tmp_path):
    np = pytest.importorskip("numpy")
    generator.write_train_step_categorical(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = np.load(tmp_path / "train_step_cat.npz")
    committed = np.load(DATA_DIR / "train_step_cat.npz")
    assert sorted(fresh.files) == sorted(committed.files)
    for name in committed.files:
        assert np.allclose(fresh[name], committed[name], atol=1e-6), name


@needs_official
def test_generator_reproduces_committed_evaluation(generator, tmp_path):
    np = pytest.importorskip("numpy")
    generator.write_evaluation(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = json.loads((tmp_path / "evaluation.json").read_text())
    assert fresh == _load_json("evaluation.json")
    fresh_npz = np.load(tmp_path / "evaluation.npz")
    committed = np.load(DATA_DIR / "evaluation.npz")
    for name in committed.files:
        assert np.allclose(fresh_npz[name], committed[name], atol=1e-6), name


@needs_official
def test_generator_reproduces_committed_ablation(generator, tmp_path):
    generator.write_ablation(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = json.loads((tmp_path / "ablation.json").read_text())
    assert fresh == _load_json("ablation.json")


@needs_official
def test_generator_main_writes_meta_with_matching_file_list(
    generator, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_oracle.py",
            "--official",
            CAIRO_OFFICIAL,
            "--out",
            str(tmp_path),
        ],
    )
    generator.main()
    meta = json.loads((tmp_path / "meta.json").read_text())
    on_disk = sorted(p.name for p in tmp_path.iterdir() if p.name != "meta.json")
    assert sorted(meta["files"]) == on_disk
    assert meta["device"] == "cpu"


@needs_official
def test_generator_script_runs_from_command_line(tmp_path):
    # Runs the file as a script, the way the README tells users to. The other
    # generator tests call main() directly, so they miss a missing
    # `if __name__ == "__main__"` guard.
    result = subprocess.run(
        [
            sys.executable,
            str(ORACLE_DIR / "generate_oracle.py"),
            "--official",
            CAIRO_OFFICIAL,
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    meta = json.loads((tmp_path / "meta.json").read_text())
    committed = sorted(p.name for p in DATA_DIR.iterdir() if p.name != "meta.json")
    assert sorted(meta["files"]) == committed


@needs_official
def test_generator_reproduces_committed_key_discovery(generator, tmp_path):
    generator.write_key_discovery(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = json.loads((tmp_path / "key_discovery.json").read_text())
    assert fresh == _load_json("key_discovery.json")


@needs_official
def test_generator_reproduces_committed_item_profiles(generator, tmp_path):
    generator.write_item_profiles(tmp_path, Path(CAIRO_OFFICIAL))
    fresh = json.loads((tmp_path / "item_profiles.json").read_text())
    assert fresh == _load_json("item_profiles.json")
