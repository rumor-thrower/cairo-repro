import json
from pathlib import Path

import pytest

ORACLE_DIR = Path(__file__).resolve().parents[1] / "oracle" / "data"


def require_oracle_dir() -> Path:
    """Skip the calling test when the oracle files are not checked out.

    `oracle/data` is not tracked in git, so a fresh clone has none of it.
    """
    if not ORACLE_DIR.is_dir():
        pytest.skip(f"oracle data not present at {ORACLE_DIR}")
    return ORACLE_DIR


@pytest.fixture(scope="session")
def oracle_dir() -> Path:
    return require_oracle_dir()


@pytest.fixture(scope="session")
def load_oracle():
    """Return a function that parses one oracle JSON file by name."""

    def load(name: str):
        return json.loads((require_oracle_dir() / name).read_text())

    return load


@pytest.fixture(scope="session")
def encode():
    """Stand-in encoder, the same one the oracle generator uses."""

    def _encode(texts):
        return [[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts]

    return _encode
