"""Adapter from an OpenAI-style chat client to the pipeline's `ChatModel`.

The pipeline calls `complete(prompts, metas)` and expects one answer per prompt, or
None for a failed call. By default this adapter sends one request per prompt,
in order, the way the official `ask_prompts_sequential` does, with the same
defaults (`gpt-4o-mini`, temperature 1.0, 6000 max tokens). `max_workers` > 1
runs the requests concurrently; answers still come back in prompt order.

The client is passed in, so the package needs no OpenAI dependency. Nothing
here calls the network unless the caller passes a real client.

Deviation: the official code returns the string "Error: ..." on failure. This
adapter returns None and warns, so the pipeline can skip the item.
"""

from __future__ import annotations

import json
import threading
import time
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


class OpenAIChat:
    def __init__(
        self,
        client: Any,
        model: str = "gpt-4o-mini",
        *,
        temperature: float = 1.0,
        max_tokens: int = 6000,
        json_object: bool = False,
        system_message: str | None = None,
        max_workers: int = 1,
        store: bool = False,
        call_log: Path | None = None,
        stage: str | None = None,
        run_id: str | None = None,
    ):
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_object = json_object
        self.system_message = system_message
        self.max_workers = max_workers
        # `store` asks OpenAI to keep requests for the dashboard logs; the prompts
        # then go to OpenAI storage, so it is off by default. `call_log` appends
        # every call to a local JSONL file, for `tail -f`.
        self.store = store
        self.call_log = call_log
        # `stage` names the pipeline stage (e.g. "extraction") and `run_id` the run,
        # so each log line can be traced back to them. Both are optional.
        self.stage = stage
        self.run_id = run_id
        self._log_lock = threading.Lock()

    def complete(
        self,
        prompts: list[str],
        metas: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[str | None]:
        """One answer per prompt, in prompt order.

        `metas[i]` describes prompt `i` (e.g. its item key) and goes into that
        call's log line; it is not sent to the model. Without `metas`, the log
        has `meta: null`.

        With `max_workers` > 1 the requests run on a thread pool. `map` keeps
        the order of the answers, so the caller sees the same list either way.
        """
        if metas is None:
            metas = [None] * len(prompts)
        if len(metas) != len(prompts):
            raise ValueError(f"{len(metas)} metas for {len(prompts)} prompts")
        if self.max_workers == 1 or len(prompts) <= 1:
            out = [self._ask(p, m) for p, m in zip(prompts, metas, strict=True)]
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                out = list(pool.map(self._ask, prompts, metas))
        failed = sum(answer is None for answer in out)
        if failed:
            warnings.warn(f"{failed} of {len(prompts)} LLM calls failed")
        return out

    def _ask(self, prompt: str, meta: dict[str, Any] | None = None) -> str | None:
        messages = []
        if self.system_message:
            messages.append({"role": "system", "content": self.system_message})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.json_object:
            kwargs["response_format"] = {"type": "json_object"}
        if self.store:
            kwargs["store"] = True
        answer: str | None = None
        error: str | None = None
        started = time.time()
        try:
            resp = self.client.chat.completions.create(**kwargs)
            answer = resp.choices[0].message.content
        except Exception as exc:  # the SDK raises several error types
            error = str(exc)
            warnings.warn(f"LLM call failed: {exc}")
        self._log(prompt, answer, error, time.time() - started, meta)
        return answer

    def _log(
        self,
        prompt: str,
        answer: str | None,
        error: str | None,
        seconds: float,
        meta: dict[str, Any] | None,
    ) -> None:
        if self.call_log is None:
            return
        record = {
            "run_id": self.run_id,
            "stage": self.stage,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seconds": round(seconds, 2),
            "model": self.model,
            "prompt": prompt,
            "answer": answer,
            "error": error,
            "meta": meta,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._log_lock, self.call_log.open("a") as f:
            f.write(line)
