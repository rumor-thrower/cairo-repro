"""Reranking stage: prompt assembly, response parsing and rank lookup (paper 4.3).

Mirrors `reranking/prompt_builder.py` (`build_rerank_info`, `build_rerank_prompt`)
and `reranking/main.py` (`_parse_ranking_asin`, `_gt_rank`) of the official code.
All objective and subjective ablations are supported: objective `selection`,
`random`, `all`, `raw`; subjective `selection`, `random`, `all`; and `obj_for_sub`.
Random choices come from a caller-supplied `random.Random`, drawn in the same
order as the official code draws from the global `random` module.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from cairo_repro.llm.prompt_spans import Span, fill_with_spans
from cairo_repro.profiling.extraction import strip_code_fences
from cairo_repro.profiling.subjective import rank_traits

# Metadata fields the official code reads when the item has no objective row,
# or its row lacks the column (see `_selection_value`).
META_FEATURES = ("price", "average_rating", "rating_number")
# Columns the official code never shows as objective features.
OBJ_SKIP_COLS = frozenset({"parent_asin", "title"})
RANDOM_OBJECTIVE_COUNT = 5
NO_TRAIT = "N/A"
TRAIT_KEY = "Feature that can appeal to the user"
TRAIT_LINE = f'"{TRAIT_KEY}": "{{}}"'
OBJECTIVE_MODES = ("selection", "random", "all", "raw")
SUBJECTIVE_MODES = ("selection", "random", "all")


@dataclass(frozen=True)
class Objectives:
    """Objective feature table: column names plus one row (feature -> value) per item.

    A value of None stands for a missing value (NaN in the official DataFrame).
    """

    columns: Sequence[str]
    rows: Mapping[str, Mapping[str, object]]


@dataclass(frozen=True)
class Subjective:
    trait_id: str
    parent_asin: str
    name: str
    description: str
    embedding: Sequence[float]
    related_features: Sequence[str] = ()


def subjectives_from_rows(rows: Sequence[Mapping[str, object]]) -> list[Subjective]:
    """`Subjective` traits from the rows of `subjective_rows` (`result.subjective`).

    The model-given `ID` can repeat across items, so `trait_id` is the item's
    ASIN, the ID and the row index; it is unique within the list. A row whose
    name or description is missing (JSON null) is kept with an empty string.
    """
    return [
        Subjective(
            trait_id=f"{row['parent_asin']}-{row.get('ID')}-{i}",
            parent_asin=str(row["parent_asin"]),
            name=str(row.get("name") or ""),
            description=str(row.get("description") or ""),
            embedding=[float(x) for x in row["embedding"]],  # type: ignore[attr-defined]
        )
        for i, row in enumerate(rows)
    ]


@dataclass(frozen=True)
class RerankSample:
    user_id: str
    history: Sequence[str]
    candidates: Sequence[str]


@dataclass
class RerankInputs:
    subjectives: Sequence[Subjective]
    objectives: Objectives
    masks: Mapping[str, Mapping[str, Sequence[str]]]  # user -> asin -> features
    user_embeddings: Mapping[str, Sequence[float]]
    item_meta: Mapping[str, Mapping[str, object]]  # asin -> title, META_FEATURES
    max_history_len: int = 50
    # The `subjectives` object the index was built from, and asin -> its traits.
    _trait_index: (
        tuple[Sequence[Subjective], Mapping[str, Sequence[Subjective]]] | None
    ) = field(default=None, init=False, repr=False, compare=False)

    def traits_of(self, asin: str) -> Sequence[Subjective]:
        """The subjective traits of one item, in `subjectives` order.

        The index is built on first use and rebuilt when `subjectives` is set to a
        different object. Edits made in place to the same list are not noticed.
        """
        cached = self._trait_index
        if cached is not None and cached[0] is self.subjectives:
            return cached[1].get(asin, ())
        grouped: dict[str, list[Subjective]] = {}
        for t in self.subjectives:
            grouped.setdefault(t.parent_asin, []).append(t)
        cached = (self.subjectives, {a: tuple(ts) for a, ts in grouped.items()})
        self._trait_index = cached
        return cached[1].get(asin, ())


@dataclass(frozen=True)
class PromptOptions:
    objective: str = "selection"
    subjective: str = "selection"
    obj_for_sub: bool = False
    raw_meta: Mapping[str, str] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVE_MODES:
            raise ValueError(f"unknown objective ablation: {self.objective!r}")
        if self.subjective not in SUBJECTIVE_MODES:
            raise ValueError(f"unknown subjective ablation: {self.subjective!r}")

    @property
    def needs_rng(self) -> bool:
        return self.objective == "random" or self.subjective == "random"


def _title(inputs: RerankInputs, asin: str) -> str:
    return str(inputs.item_meta.get(asin, {}).get("title", asin))


def _trait_line(t: Subjective) -> str:
    """A trait as the `name; description` text shown in the prompt."""
    return f"{t.name}; {t.description}"


def _subjective_texts(
    inputs: RerankInputs,
    user_id: str,
    asins: Sequence[str],
    opts: PromptOptions,
    rng: random.Random | None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Trait texts per item and the related objective features (obj_for_sub).

    Only `selection` for a user with an embedding reads `user_id`; every other
    case returns the same result for any user.
    """
    if opts.subjective != "selection":
        return _sampled_texts(inputs, asins, opts.subjective, rng)
    if user_id not in inputs.user_embeddings:
        return {}, {}
    return _selection_texts(inputs, user_id, asins, opts.obj_for_sub)


def _selection_texts(
    inputs: RerankInputs,
    user_id: str,
    asins: Sequence[str],
    obj_for_sub: bool,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Each item's most similar trait to `user_id` (which must have an embedding)."""

    def top_trait(asin: str) -> Subjective | None:
        """Most similar trait to the user by dot product, or None if none is usable."""
        traits = inputs.traits_of(asin)
        if not traits:
            return None
        ranked = rank_traits(
            inputs.user_embeddings[user_id],
            [(t.trait_id, t.embedding) for t in traits],
            "dot",
        )
        return next(t for t in traits if t.trait_id == ranked[0])

    tops = {a: top for a in asins if (top := top_trait(a)) is not None}
    texts = {a: [_trait_line(t)] for a, t in tops.items()}
    related = (
        {a: list(t.related_features) for a, t in tops.items()} if obj_for_sub else {}
    )
    return texts, related


def _sampled_texts(
    inputs: RerankInputs,
    asins: Sequence[str],
    mode: str,
    rng: random.Random | None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The `random` or `all` ablation: traits chosen without the user.

    Random draws happen first, one per item with traits, in the order of `asins`.
    """
    texts: dict[str, list[str]] = {}
    for asin in asins:
        traits = inputs.traits_of(asin)
        if not traits:
            continue
        if mode == "random":
            pick = _require_rng(rng).choice(traits)
            texts[asin] = [_trait_line(pick)]
        else:
            texts[asin] = [_trait_line(t) for t in traits]
    return texts, {}


def _require_rng(rng: random.Random | None) -> random.Random:
    if rng is None:
        raise ValueError("a random ablation needs an explicit random.Random")
    return rng


def _selection_value(
    inputs: RerankInputs,
    row: Mapping[str, object] | None,
    meta: Mapping[str, object],
    feat: str,
) -> object | None:
    """The objective row's value when the table has the column; otherwise the
    metadata value for a `META_FEATURES` name. None means nothing to show."""
    if row is not None and feat in inputs.objectives.columns:
        return row.get(feat)
    if feat in META_FEATURES:
        return meta.get(feat)
    return None


def _selection_features(
    inputs: RerankInputs,
    user_id: str,
    asin: str,
    related: Sequence[str],
) -> list[tuple[str, object | None]]:
    """The user's adafs features, then the related ones not already chosen."""
    adafs = list(inputs.masks.get(user_id, {}).get(asin, []))
    adafs_set = set(adafs)
    chosen = adafs + [f for f in related if f not in adafs_set]
    row = inputs.objectives.rows.get(asin)
    meta = inputs.item_meta.get(asin, {})
    return [(f, _selection_value(inputs, row, meta, f)) for f in chosen]


def _sampled_features(
    inputs: RerankInputs,
    asin: str,
    mode: str,
    rng: random.Random | None,
) -> list[tuple[str, object | None]]:
    """The `random` or `all` ablation: objective columns of the item's row.
    An item without a row draws nothing from `rng`."""
    row = inputs.objectives.rows.get(asin)
    if row is None:
        return []
    cols = [c for c in inputs.objectives.columns if c not in OBJ_SKIP_COLS]
    if mode == "random":
        cols = _require_rng(rng).sample(cols, min(RANDOM_OBJECTIVE_COUNT, len(cols)))
    return [(c, row.get(c)) for c in cols]


def _objective_parts(
    inputs: RerankInputs,
    user_id: str,
    asin: str,
    opts: PromptOptions,
    related: Sequence[str],
    rng: random.Random | None,
) -> dict[str, str]:
    """`Feature -> value` lines for one item, in the official order."""
    parts: dict[str, str] = {"Title": _title(inputs, asin)}

    if opts.objective == "selection":
        pairs = _selection_features(inputs, user_id, asin, related)
    elif opts.objective in ("random", "all"):
        pairs = _sampled_features(inputs, asin, opts.objective, rng)
    else:  # raw
        raw = (opts.raw_meta or {}).get(asin, "")
        pairs = [("Item Metadata", raw)] if raw else []

    parts.update((feat, str(value)) for feat, value in pairs if value is not None)
    return parts


def _item_block(parts: Mapping[str, str], asin: str, texts: Sequence[str]) -> str:
    """The JSON-like block for one item, as in the official `describe_item`."""
    obj_lines = "\n".join(f'"{k}": "{v}"' for k, v in parts.items())
    sub_lines = "\n".join(TRAIT_LINE.format(t) for t in (texts or [NO_TRAIT]))
    inner = "{\n" + f'"parent_asin": "{asin}"\n' + obj_lines + "\n" + sub_lines + "\n}"
    return f'"{asin}": {inner}'


@dataclass(frozen=True)
class ItemFields:
    """The two parts of one item block: `Feature -> value` lines and trait texts.
    `traits` may be empty, in which case the block shows `NO_TRAIT`."""

    objective: Mapping[str, str]
    traits: Sequence[str]


def item_fields(
    inputs: RerankInputs,
    user_id: str,
    asin: str,
    options: PromptOptions = PromptOptions(),
    rng: random.Random | None = None,
) -> ItemFields:
    """The parts of one item's block for one user, as `rerank_parts` builds them for
    a sample whose only item is `asin`. Random ablations draw from `rng` as there."""
    texts, related = _subjective_texts(inputs, user_id, [asin], options, rng)
    parts = _objective_parts(inputs, user_id, asin, options, related.get(asin, []), rng)
    return ItemFields(parts, tuple(texts.get(asin, [])))


def item_block(fields: ItemFields, asin: str) -> str:
    """The block text for `fields`, the same text `rerank_parts` writes for `asin`."""
    return _item_block(fields.objective, asin, fields.traits)


def build_rerank_prompt(
    sample: RerankSample,
    inputs: RerankInputs,
    template: str,
    user_profile_text: str | None = None,
    options: PromptOptions = PromptOptions(),
    rng: random.Random | None = None,
) -> tuple[str, dict[str, str]]:
    """Fill the rerank template. Returns (prompt, asin -> title for candidates).

    `template` must already have its `{dataset_domain}` filled in. `rng` is needed
    only for the `random` ablations; it is consumed in the official order.
    """
    parts = rerank_parts(sample, inputs, options, rng)
    prompt = fill_rerank_template(template, parts, user_profile_text)
    titles = {a: _title(inputs, a) for a in sample.candidates}
    return prompt, titles


def rerank_parts(
    sample: RerankSample,
    inputs: RerankInputs,
    options: PromptOptions = PromptOptions(),
    rng: random.Random | None = None,
) -> dict[str, str]:
    """The filled-in blocks of one prompt: `history`, `candidates`, `asin_list`.

    Random ablations draw from `rng` here, so call this once per sample; calling
    it again would consume the draws twice.
    """
    history = list(sample.history)[-inputs.max_history_len :]
    candidates = list(sample.candidates)
    user = sample.user_id
    all_asins = list(dict.fromkeys(history + candidates))

    texts, related = _subjective_texts(inputs, user, all_asins, options, rng)

    def blocks(asins: Sequence[str]) -> str:
        return "\n\n".join(
            _item_block(
                _objective_parts(inputs, user, a, options, related.get(a, []), rng),
                a,
                texts.get(a, []),
            )
            for a in asins
        )

    history_blocks = blocks(history)
    candidate_blocks = blocks(candidates)
    asin_list = "[" + ",\n".join(f'"{a}"' for a in candidates) + "]"
    return {
        "history": history_blocks,
        "candidates": candidate_blocks,
        "asin_list": asin_list,
    }


def fill_rerank_template(
    template: str, parts: Mapping[str, str], user_profile_text: str | None = None
) -> str:
    """Put the blocks from `rerank_parts` into the template. No randomness here."""
    return fill_rerank_template_spans(template, parts, user_profile_text)[0]


def fill_rerank_template_spans(
    template: str,
    values: Mapping[str, str],
    user_profile_text: str | None = None,
) -> tuple[str, dict[str, Span]]:
    """`fill_rerank_template` plus the span of each value. `values` holds the blocks
    from `rerank_parts`, and may hold more (such as `dataset_domain`)."""
    kwargs = dict(values)
    if user_profile_text is not None:
        kwargs["user_profile"] = user_profile_text
    return fill_with_spans(template, kwargs)


def _collect_valid_asins(entries: list, valid: set[str]) -> list[str]:
    """Stripped ASINs from `entries` that are in `valid`, first occurrence only.
    Each entry is an object with "asin" or a bare string; others are skipped."""
    seen: set[str] = set()
    ranked: list[str] = []
    for entry in entries:
        if isinstance(entry, dict):
            asin = entry.get("asin", "")
        elif isinstance(entry, str):
            asin = entry
        else:
            continue
        if not isinstance(asin, str):
            continue
        asin = asin.strip()
        if asin in valid and asin not in seen:
            seen.add(asin)
            ranked.append(asin)
    return ranked


def parse_ranking(raw: str, candidates: Sequence[str]) -> list[str]:
    """Candidate ASINs in the order the model ranked them.

    Accepts entries as objects with "asin" or as bare strings. Drops unknown
    and repeated ASINs and strips whitespace. Code fences are stripped first.
    Invalid JSON gives [].
    Deviations from the official parser, which is not reached by any oracle
    case: non-object JSON (e.g. "null") and non-list "ranking" give [] here
    instead of raising, and non-string "asin" values are skipped.
    """
    if not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(strip_code_fences(raw))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, dict):
        return []
    entries = parsed.get("ranking", [])
    if not isinstance(entries, list):
        return []

    return _collect_valid_asins(entries, set(candidates))


def gt_rank(ranked: Sequence[str], gt: str, n_candidates: int) -> int:
    """1-indexed rank of the ground truth; n_candidates if it was not ranked."""
    try:
        return ranked.index(gt) + 1
    except ValueError:
        return n_candidates
