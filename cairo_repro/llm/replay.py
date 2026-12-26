"""Answers replayed from a recorded call log (`llm_calls.jsonl`), with no network.

A run with `--llm openai` writes one line per call: its stage, the prompt and
the answer. Replaying that log through the same pipeline rebuilds the same
intermediate values without paying for the calls again. A prompt that is not in
the log is an error, so a changed template or input shows up at once.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class ReplayChat:
    """Chat model for one stage: returns the recorded answers, in call order.

    Sampled calls can repeat a prompt with different answers (temperature 1.0),
    so each prompt keeps the list of its recorded answers, in log order. The n-th
    call with a prompt gets the n-th recorded answer. A failed call is recorded
    as None and replays as None. Asking for more calls than were recorded is an
    error, as is a prompt that was never recorded.
    """

    def __init__(self, log_path: Path, stage: str):
        self.stage = stage
        self.answers: dict[str, list[str | None]] = {}
        with log_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row: dict[str, Any] = json.loads(line)
                if row.get("stage") != self.stage:
                    continue
                self.answers.setdefault(row["prompt"], []).append(row.get("answer"))
        self._next: dict[str, int] = {}

    def complete(
        self,
        prompts: list[str],
        metas: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[str | None]:
        missing = [p for p in prompts if p not in self.answers]
        if missing:
            raise KeyError(
                f"{len(missing)} {self.stage} prompt(s) are not in the recorded log; "
                f"first starts with {missing[0][:80]!r}"
            )
        out: list[str | None] = []
        for p in prompts:
            i = self._next.get(p, 0)
            recorded = self.answers[p]
            if i >= len(recorded):
                raise KeyError(
                    f"{self.stage} prompt called {i + 1} times, but the log has "
                    f"{len(recorded)} call(s) for it; first starts with {p[:80]!r}"
                )
            self._next[p] = i + 1
            out.append(recorded[i])
        return out
