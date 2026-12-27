import random

import pytest

from cairo_repro.rerank.rerank import (
    Objectives,
    PromptOptions,
    RerankInputs,
    Subjective,
    _subjective_texts,
)


def _inputs():
    subjectives = [
        Subjective("a-fun", "A1", "fun", "playful", [1.0, 0.0], ("Brand", "price")),
        Subjective("a-calm", "A1", "calm", "quiet", [0.0, 1.0], ("Color",)),
        Subjective("c-bold", "C1", "bold", "loud", [0.6, 0.6]),
    ]
    return RerankInputs(
        subjectives=subjectives,
        objectives=Objectives(columns=[], rows={}),
        masks={},
        # U1 is closer to "calm" (0.9) than to "fun" (0.1) on A1.
        user_embeddings={"U1": [0.1, 0.9]},
        item_meta={},
    )


def test_selection_gives_the_top_trait_per_item():
    texts, related = _subjective_texts(
        _inputs(), "U1", ["A1", "C1"], PromptOptions(subjective="selection"), None
    )
    assert texts == {"A1": ["calm; quiet"], "C1": ["bold; loud"]}
    assert related == {}


def test_selection_with_obj_for_sub_gives_related_features_of_top_trait():
    opts = PromptOptions(subjective="selection", obj_for_sub=True)
    _, related = _subjective_texts(_inputs(), "U1", ["A1", "C1"], opts, None)
    assert related == {"A1": ["Color"], "C1": []}


def test_selection_without_user_embedding_gives_nothing():
    texts, related = _subjective_texts(
        _inputs(),
        "U9",
        ["A1"],
        PromptOptions(subjective="selection", obj_for_sub=True),
        None,
    )
    assert texts == {}
    assert related == {}


def test_items_without_traits_get_no_entry():
    texts, related = _subjective_texts(
        _inputs(),
        "U1",
        ["B1"],
        PromptOptions(subjective="selection", obj_for_sub=True),
        None,
    )
    assert texts == {} and related == {}


def test_all_keeps_every_trait_of_each_item_in_order():
    texts, related = _subjective_texts(
        _inputs(), "U1", ["A1", "C1"], PromptOptions(subjective="all"), None
    )
    assert texts == {
        "A1": ["fun; playful", "calm; quiet"],
        "C1": ["bold; loud"],
    }
    assert related == {}


def test_random_draws_one_trait_per_item_in_asin_order():
    inputs = _inputs()
    texts, _ = _subjective_texts(
        inputs,
        "U1",
        ["A1", "C1"],
        PromptOptions(subjective="random"),
        random.Random(7),
    )
    ref = random.Random(7)
    a1_traits = [t for t in inputs.subjectives if t.parent_asin == "A1"]
    c1_traits = [t for t in inputs.subjectives if t.parent_asin == "C1"]
    expected_a1 = ref.choice(a1_traits)
    expected_c1 = ref.choice(c1_traits)
    assert texts == {
        "A1": [f"{expected_a1.name}; {expected_a1.description}"],
        "C1": [f"{expected_c1.name}; {expected_c1.description}"],
    }


def test_random_does_not_draw_for_items_without_traits():
    # "B1" has no traits, so it must not consume a draw: C1's pick is the same
    # as when C1 is the only item.
    alone, _ = _subjective_texts(
        _inputs(), "U1", ["C1"], PromptOptions(subjective="random"), random.Random(7)
    )
    with_empty, _ = _subjective_texts(
        _inputs(),
        "U1",
        ["B1", "C1"],
        PromptOptions(subjective="random"),
        random.Random(7),
    )
    assert with_empty["C1"] == alone["C1"]
    assert "B1" not in with_empty


def test_random_needs_rng_for_items_with_traits():
    with pytest.raises(ValueError, match="random.Random"):
        _subjective_texts(
            _inputs(), "U1", ["A1"], PromptOptions(subjective="random"), None
        )


def test_random_needs_no_rng_when_no_item_has_traits():
    texts, related = _subjective_texts(
        _inputs(), "U1", ["B1"], PromptOptions(subjective="random"), None
    )
    assert texts == {} and related == {}
