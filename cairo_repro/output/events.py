"""Pipeline events: things that were skipped or failed, written to `events.jsonl`.

The LLM call log only has calls. An item that vanishes from the result, such as
one whose answer could not be parsed, leaves no trace there. Each event says
which stage it happened in, what kind it was, and which item, user or review it
concerns. The fields are the same keys the call log uses in `meta`
(`parent_asin`, `user_id`, `review_index`), so the two logs can be joined.

Kinds:
  call_failed     the LLM call returned no answer (its error is in the call log)
  unparseable     an answer came back, but it was not the expected JSON
  no_metadata     interactions of an item with no metadata row were dropped
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class EventLog:
    """Appends one JSON line per event. With no path, events are discarded."""

    def __init__(self, path: Path | None, run_id: str | None = None):
        self.path = path
        self.run_id = run_id
        self._lock = threading.Lock()

    def record(self, stage: str, kind: str, **fields: Any) -> None:
        if self.path is None:
            return
        row = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": self.run_id,
            "stage": stage,
            "kind": kind,
            **fields,
        }
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock, self.path.open("a") as f:
            f.write(line)
