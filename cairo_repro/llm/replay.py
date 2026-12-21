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
    """Chat model for one stage: returns the recorded answer for each prompt.

    The answer of a prompt is the last recorded non-null one. A prompt whose
    recorded answers are all null replays as None, the same as a failed call.
    """

    def __init__(self, log_path: Path, stage: str):
        self.stage = stage
        self.answers: dict[str, str | None] = {}
        with log_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row: dict[str, Any] = json.loads(line)
                if row.get("stage") != self.stage:
                    continue
                prompt = row["prompt"]
                if row.get("answer") is not None or prompt not in self.answers:
                    self.answers[prompt] = row.get("answer")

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
        return [self.answers[p] for p in prompts]
