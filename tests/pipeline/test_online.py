"""Online filter on a small index: masks per pair, trait line, unknown user."""

import pytest

from cairo_repro.output.index import load_index
from cairo_repro.pipeline.online import filter_user
from tests.output.test_index import ITEMS, built  # noqa: F401  (fixture)


def test_every_history_and_candidate_item_gets_features_and_a_block(built):  # noqa: F811
    folder, _, _, _ = built
    f = filter_user(load_index(folder), "u0")
    for asin in ["a0", "a1", "a2", "a3"]:
        assert asin in f.features
        assert len(f.features[asin]) <= 2  # k=2 in the test model
        assert f.blocks[asin].startswith(f'"{asin}"')
        assert f"title {asin}" in f.blocks[asin]
    assert f.candidates == ["a1", "a2", "a3"]
    assert f.gold == "a1"
    assert f.seconds >= 0


def test_chosen_trait_is_shown_for_its_item_only(built):  # noqa: F811
    folder, _, _, _ = built
    f = filter_user(load_index(folder), "u0")
    assert "Cozy; warm" in f.blocks["a1"]
    assert "Cozy" not in f.blocks["a2"]


def test_unknown_user_is_an_error(built):  # noqa: F811
    folder, _, _, _ = built
    with pytest.raises(KeyError):
        filter_user(load_index(folder), "nobody")


def test_items_are_the_index_items(built):  # noqa: F811
    folder, _, _, _ = built
    assert list(load_index(folder).items["parent_asin"]) == ITEMS
