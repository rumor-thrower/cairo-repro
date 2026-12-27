from cairo_repro.rerank.rerank import Objectives, RerankInputs, Subjective


def _inputs(subjectives):
    return RerankInputs(
        subjectives=subjectives,
        objectives=Objectives(columns=[], rows={}),
        masks={},
        user_embeddings={},
        item_meta={},
    )


def _trait(trait_id, asin):
    return Subjective(trait_id, asin, trait_id, "d", [1.0])


def test_traits_of_groups_by_item_in_subjectives_order():
    a1, c1, a2 = _trait("a1", "A1"), _trait("c1", "C1"), _trait("a2", "A1")
    inputs = _inputs([a1, c1, a2])
    assert list(inputs.traits_of("A1")) == [a1, a2]
    assert list(inputs.traits_of("C1")) == [c1]


def test_item_without_traits_gets_an_empty_sequence():
    inputs = _inputs([_trait("a1", "A1")])
    assert list(inputs.traits_of("Z9")) == []


def test_index_is_built_once_while_subjectives_is_unchanged():
    inputs = _inputs([_trait("a1", "A1")])
    first = inputs.traits_of("A1")
    assert inputs.traits_of("A1") is first


def test_reassigning_subjectives_rebuilds_the_index():
    inputs = _inputs([_trait("a1", "A1")])
    inputs.traits_of("A1")
    new = _trait("a9", "A1")
    inputs.subjectives = [new]
    assert list(inputs.traits_of("A1")) == [new]


def test_in_place_edit_of_the_same_list_is_not_seen():
    # Documented limitation: the index is keyed on the list object, not its contents.
    traits = [_trait("a1", "A1")]
    inputs = _inputs(traits)
    inputs.traits_of("A1")
    traits.append(_trait("a2", "A1"))
    assert [t.trait_id for t in inputs.traits_of("A1")] == ["a1"]


def test_cache_does_not_affect_equality():
    traits = [_trait("a1", "A1")]
    filled, fresh = _inputs(traits), _inputs(traits)
    filled.traits_of("A1")
    assert filled == fresh
