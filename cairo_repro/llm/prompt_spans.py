"""Fill a prompt template and record where each value landed in the result.

The call log stores each prompt part with its `start` and `end` offsets, so a
viewer can highlight it without searching the prompt. A search could pick the
wrong place when a value also appears in the template text or when a short value
repeats, so the offsets are taken while the template is filled.
"""

from __future__ import annotations

from collections.abc import Mapping
from string import Formatter

Span = tuple[int, int]  # (start, end), with end exclusive


def fill_with_spans(
    template: str, values: Mapping[str, str]
) -> tuple[str, dict[str, Span]]:
    """`template.format(**values)` plus the span of each placeholder's value.

    Only plain `{name}` fields are accepted (no conversions or format specs), which
    is all the official prompts use. Escaped braces (`{{`, `}}`) stay literal, and
    a value that contains placeholder-like text is not reinterpreted. A name that
    appears more than once keeps the span of its first occurrence. A name missing
    from `values` raises KeyError, as `str.format` does. Extra values are ignored.
    """
    out: list[str] = []
    spans: dict[str, Span] = {}
    pos = 0
    for literal, name, spec, conversion in Formatter().parse(template):
        out.append(literal)
        pos += len(literal)
        if name is None:
            continue
        if spec or conversion or not name:
            raise ValueError(f"only plain {{name}} fields are supported, got {name!r}")
        value = str(values[name])
        spans.setdefault(name, (pos, pos + len(value)))
        out.append(value)
        pos += len(value)
    return "".join(out), spans
