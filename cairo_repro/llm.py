"""Adapter from an OpenAI-style chat client to the pipeline's `ChatModel`.

The pipeline calls `complete(prompts)` and expects one answer per prompt, or
None for a failed call. This adapter sends one request per prompt, in order,
the way the official `ask_prompts_sequential` does, with the same defaults
(`gpt-4o-mini`, temperature 1.0, 6000 max tokens).

The client is passed in, so the package needs no OpenAI dependency. Nothing
here calls the network unless the caller passes a real client.

Deviation: the official code returns the string "Error: ..." on failure. This
adapter returns None and warns, so the pipeline can skip the item.
"""

from __future__ import annotations

import warnings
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
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_object = json_object
        self.system_message = system_message

    def complete(self, prompts: list[str]) -> list[str | None]:
        out: list[str | None] = []
        failed = 0
        for prompt in prompts:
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
            try:
                resp = self.client.chat.completions.create(**kwargs)
                out.append(resp.choices[0].message.content)
            except Exception as exc:  # the SDK raises several error types
                failed += 1
                out.append(None)
                warnings.warn(f"LLM call failed: {exc}")
        if failed:
            warnings.warn(f"{failed} of {len(prompts)} LLM calls failed")
        return out
