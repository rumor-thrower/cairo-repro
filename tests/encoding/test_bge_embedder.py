"""Parity of `BGEM3Embedder` with the official `BGEM3FlagModel` oracle.

Skipped unless `FlagEmbedding` and the cached `BAAI/bge-m3` weights are
available (run it in the oracle environment with `HF_HUB_OFFLINE=1`).

Tolerance: the oracle is fp32 on CPU (FlagEmbedding turns `use_fp16` off on
CPU), and the adapter runs the same model with the same settings, so the
vectors should agree up to float32 rounding from thread and BLAS order.
`atol=1e-5` per element is far above that noise (~1e-7) and far below any
real change: fp16 inference shifts elements by ~1e-3, and a different model
or pooling changes them by ~1e-2 or more. Cosine >= 0.99999 checks the same
thing per vector.
"""

import numpy as np
import pytest

ATOL = 1e-5
MIN_COSINE = 0.99999


@pytest.fixture(scope="module")
def embedder():
    pytest.importorskip("FlagEmbedding")
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache("BAAI/bge-m3", "config.json"), str):
        pytest.skip("BAAI/bge-m3 is not in the Hugging Face cache")
    from cairo_repro.encoding.embedding import BGEM3Embedder

    return BGEM3Embedder(use_fp16=False, devices="cpu")


def test_dense_vectors_match_official(embedder, oracle_dir):
    oracle = np.load(oracle_dir / "bge_dense.npz")
    texts = [str(t) for t in oracle["texts"]]
    want = oracle["dense_vecs"]

    got = embedder.encode(texts, batch_size=24, max_length=2048)["dense_vecs"]

    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float32
    assert got.shape == want.shape
    max_err = float(np.abs(got - want).max())
    cosine = (got * want).sum(axis=1) / (
        np.linalg.norm(got, axis=1) * np.linalg.norm(want, axis=1)
    )
    print(f"max abs error {max_err:.3e}, min cosine {cosine.min():.8f}")
    np.testing.assert_allclose(got, want, atol=ATOL, rtol=0)
    assert cosine.min() >= MIN_COSINE
