"""Fixed-size chunk boundaries, shared by the batched LLM calls and the trainer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


def chunk_slices(n: int, size: int) -> list[slice]:
    """Consecutive slices covering range(n), each of length `size` except the last."""
    return [slice(s, s + size) for s in range(0, n, size)]


def ask_in_chunks(
    ask: Callable[[list[str], list[Any]], list[T]],
    prompts: Sequence[str],
    metas: Sequence[Any],
    chunk_size: int,
) -> list[T]:
    """Call `ask` on consecutive chunks and return all answers in prompt order.

    Each call gets one chunk of `prompts` with the matching `metas`. The
    answers come back flattened, so the result lines up with `prompts`
    whenever `ask` returns one answer per prompt.
    """
    return [
        answer
        for sl in chunk_slices(len(prompts), chunk_size)
        for answer in ask(list(prompts[sl]), list(metas[sl]))
    ]
