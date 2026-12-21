import json

import numpy as np
import pytest

from cairo_repro.encoding.categorical import (
    convert_numeric_to_categorical,
    encode_numeric_feature,
)


@pytest.fixture(scope="module")
def oracle(oracle_dir):
    return json.loads((oracle_dir / "categorical.json").read_text())


@pytest.mark.parametrize("feature", ["price", "average_rating", "rating_number"])
def test_binning_matches_official(oracle, feature):
    got = convert_numeric_to_categorical(np.array(oracle["grid"]), feature)
    assert [int(v) for v in got] == oracle["binned"][feature]


@pytest.mark.parametrize("feature", ["price", "average_rating", "rating_number"])
def test_encoding_matches_official(oracle, feature):
    assert (
        encode_numeric_feature(oracle["raw_cases"][feature], feature)
        == oracle["encoded"][feature]
    )


def test_missing_values_are_zero():
    assert encode_numeric_feature([None, "n/a", ""], "price") == [0, 0, 0]


def test_nan_case_matches_official_edge_behaviour(oracle):
    raw = [float("nan") if v == "nan" else v for v in oracle["nan_case"]["raw"]]
    assert encode_numeric_feature(raw, "price") == oracle["nan_case"]["encoded"]


def test_unsupported_feature_raises(oracle):
    with pytest.raises(ValueError, match="Unsupported feature: store"):
        convert_numeric_to_categorical(np.array([1.0]), "store")
    assert oracle["unsupported_feature"] == "ValueError: Unsupported feature: store"
