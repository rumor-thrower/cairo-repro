from pathlib import Path

import pytest

ORACLE_DIR = Path(__file__).resolve().parents[1] / "oracle" / "data"


@pytest.fixture(scope="session")
def oracle_dir() -> Path:
    return ORACLE_DIR
