import json
from pathlib import Path

import pytest

ORACLE_DIR = Path(__file__).resolve().parents[1] / "oracle" / "data"


@pytest.fixture(scope="session")
def oracle_dir() -> Path:
    return ORACLE_DIR


@pytest.fixture(scope="session")
def load_oracle():
    """Return a function that parses one oracle JSON file by name."""

    def load(name: str):
        return json.loads((ORACLE_DIR / name).read_text())

    return load


@pytest.fixture(scope="session")
def encode():
    """Stand-in encoder, the same one the oracle generator uses."""

    def _encode(texts):
        return [[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts]

    return _encode
