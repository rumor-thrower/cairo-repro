"""Fixed-size chunk boundaries, shared by the batched LLM calls and the trainer."""

from __future__ import annotations


def chunk_slices(n: int, size: int) -> list[slice]:
    """Consecutive slices covering range(n), each of length `size` except the last."""
    return [slice(s, s + size) for s in range(0, n, size)]
