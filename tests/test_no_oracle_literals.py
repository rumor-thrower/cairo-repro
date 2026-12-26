"""The package must not contain oracle values as literals (design doc 6.5).

The oracle files are the official code's outputs. If one of their values is
pasted into `cairo_repro/`, a test would pass by copying the answer instead of
computing it. This test collects the values that are distinctive enough to
spot (long strings, floats with many digits) and fails if any appears as a
constant in the package source.
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "oracle" / "data"
PACKAGE = ROOT / "cairo_repro"

MIN_STRING_LEN = 20
MIN_FLOAT_DIGITS = 8  # significant digits in repr(float)
# Code names such as field keys are not outputs; a leaked answer has spaces or
# punctuation, or is a long ASIN-like id.
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _json_values(node, out: set) -> None:
    # Dict keys are field names, not outputs, so only values are collected.
    if isinstance(node, dict):
        for v in node.values():
            _json_values(v, out)
    elif isinstance(node, list):
        for v in node:
            _json_values(v, out)
    elif isinstance(node, str):
        if len(node) >= MIN_STRING_LEN and not IDENTIFIER.fullmatch(node):
            out.add(node)
    elif isinstance(node, float):
        out |= _distinctive_floats([node])


def _distinctive_floats(values) -> set[float]:
    kept = set()
    for v in values:
        f = float(v)
        if math.isfinite(f) and f != 0.0:
            digits = len(repr(f).replace("-", "").replace(".", "").lstrip("0"))
            if digits >= MIN_FLOAT_DIGITS:
                kept.add(f)
    return kept


def oracle_literals() -> tuple[set[str], set[float]]:
    if not ORACLE.is_dir():
        pytest.skip(f"oracle data not present at {ORACLE}")
    strings: set[str] = set()
    floats: set[float] = set()
    for path in sorted(ORACLE.glob("*.json")):
        found: set = set()
        _json_values(json.loads(path.read_text()), found)
        strings |= {x for x in found if isinstance(x, str)}
        floats |= {x for x in found if isinstance(x, float)}
    for path in sorted(ORACLE.glob("*.npz")):
        with np.load(path) as z:
            for key in z.files:
                arr = z[key]
                if arr.dtype.kind == "f":
                    floats |= _distinctive_floats(arr.ravel().tolist())
                elif arr.dtype.kind in "US" and arr.size:
                    strings |= {
                        str(s) for s in arr.ravel() if len(str(s)) >= MIN_STRING_LEN
                    }
    return strings, floats


def find_literals(source: str, strings: set[str], floats: set[float]) -> list[str]:
    """Return a description of each oracle value found as a constant in `source`."""
    hits: list[str] = []
    # `-0.5` parses as a unary minus on `0.5`, so compare magnitudes.
    magnitudes = {abs(f) for f in floats}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Constant):
            continue
        value = node.value
        if isinstance(value, str) and value in strings:
            hits.append(f"line {node.lineno}: string {value[:40]!r}")
        elif isinstance(value, float) and abs(value) in magnitudes:
            hits.append(f"line {node.lineno}: float {value!r}")
    return hits


def test_oracle_literals_exist_to_check_against():
    # A sanity check: the scanner has something to look for.
    strings, floats = oracle_literals()
    assert strings and floats


def test_package_has_no_oracle_literals():
    strings, floats = oracle_literals()
    problems = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for hit in find_literals(path.read_text(), strings, floats):
            problems.append(f"{path.relative_to(ROOT)} {hit}")
    assert not problems, "oracle values found in the package:\n" + "\n".join(problems)


@pytest.mark.parametrize(
    "source, expect",
    [
        ('x = "a long string that is an oracle value"', 1),
        ("x = 0.123456789012", 1),
        ("x = -0.123456789012", 1),
        ("x = 0.5", 0),
        ('x = "short"', 0),
    ],
)
def test_scanner_detects_planted_literals(source, expect):
    strings = {"a long string that is an oracle value"}
    floats = {0.123456789012}
    assert len(find_literals(source, strings, floats)) == expect
