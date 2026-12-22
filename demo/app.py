"""Gradio demo: the CAIRO stages on an index built in advance.

The offline stages (structuring, user profiles, subjective traits, AdaFS training, and
the reranking answers of the recorded run) are read from `index/`. The filtering tab
runs the online stage for one user. No LLM or embedding model runs in the app.
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from cairo_repro.output.index import load_index
from cairo_repro.pipeline.online import filter_user

INDEX = load_index(Path(__file__).resolve().parent / "index")
RUN = INDEX.manifest["run"]
COUNTS = INDEX.manifest["counts"]
USERS = sorted(INDEX.samples)
ITEMS = sorted(INDEX.inputs.item_meta)


def _title(asin: str) -> str:
    return str(INDEX.inputs.item_meta.get(asin, {}).get("title", asin))


def _item_label(asin: str) -> tuple[str, str]:
    return (f"{_title(asin)[:70]} ({asin})", asin)


def _intro() -> str:
    return (
        "# CAIRO demo\n"
        "**Research reproduction, not the paper's results.** Candidates come from "
        "our own BPR-MF rule. The data are a small Amazon Reviews 2023 sample "
        f"(Video Games, {COUNTS['users']} users, {COUNTS['items']} items).\n\n"
        "**Offline, done in advance** (run `"
        f"{RUN.get('run_id', '?')}`, seed {RUN.get('seed', '?')}): LLM structuring "
        f"of items and users, {COUNTS['traits']} subjective traits, AdaFS training, "
        "and the reranking answers of that run. The **Filter** tab runs the online "
        "stage live; the other tabs show what the offline stages stored."
    )


# --- Extract -------------------------------------------------------------------------


def show_extract(asin: str):
    if not asin:
        return [], ""
    row = INDEX.inputs.objectives.rows.get(asin, {})
    rows = [
        [k, "" if v is None else str(v)] for k, v in row.items() if k != "parent_asin"
    ]
    traits = [
        f"- **{t.name}**: {t.description}"
        for t in INDEX.inputs.subjectives
        if t.parent_asin == asin
    ]
    text = "\n".join(traits) if traits else "_No subjective traits for this item._"
    return rows, text


def _extract_tab():
    with gr.Tab("Extract"):
        item = gr.Dropdown(
            choices=[_item_label(a) for a in ITEMS],
            value=ITEMS[0],
            label="item",
        )
        fields = gr.Dataframe(
            headers=["objective feature", "value"],
            interactive=False,
            column_widths=["35%", "65%"],
            label="objective features (extraction stage)",
        )
        traits = gr.Markdown()
        item.change(show_extract, [item], [fields, traits])
    return item, fields, traits


# --- Profile -------------------------------------------------------------------------


def show_profile(user_id: str) -> str:
    if not user_id:
        return ""
    return INDEX.profiles.get(user_id, "_No profile stored for this user._")


def _profile_tab():
    with gr.Tab("Profile"):
        puser = gr.Dropdown(choices=USERS, value=USERS[0], label="user id")
        profile = gr.Textbox(label="user profile (profiling stage)", lines=10)
        puser.change(show_profile, [puser], [profile])
    return puser, profile


# --- Filter --------------------------------------------------------------------------


def run_filter(user_id: str):
    if not user_id:
        return [], "Pick a user first.", "", gr.update(choices=[], value=None)

    def _candidate_view(f):
        # Pure: depends only on `f`, so it can be tested without Gradio state.
        rows = [
            [_title(a), a, ", ".join(f.features.get(a, [])) or "(none kept)"]
            for a in f.candidates
        ]
        first = f.candidates[0] if f.candidates else None
        choices = [_item_label(a) for a in f.candidates]
        return rows, first, choices

    f = filter_user(INDEX, user_id)
    rows, first, choices = _candidate_view(f)
    summary = (
        f"**User {user_id}**: {len(f.candidates)} candidates. Online filtering took "
        f"{f.seconds * 1000:.1f} ms with no LLM call.\n\n"
        "Ground truth (last interaction, for reference): "
        f"`{_title(f.gold)}` (`{f.gold}`)"
    )
    block = f.blocks.get(first, "") if first else ""
    return rows, summary, block, gr.update(choices=choices, value=first)


def show_block(user_id: str, asin: str) -> str:
    if not user_id or not asin:
        return ""
    return filter_user(INDEX, user_id).blocks.get(asin, "")


def _filter_tab():
    with gr.Tab("Filter"):
        fuser = gr.Dropdown(choices=USERS, value=USERS[0], label="user id")
        go = gr.Button("Run online filter", variant="primary")
        summary = gr.Markdown()
        table = gr.Dataframe(
            headers=[
                "title",
                "parent_asin",
                "objective features kept (AdaFS top-k)",
            ],
            datatype=["str", "str", "str"],
            interactive=False,
            column_widths=["40%", "20%", "40%"],
            label="candidates of this user",
        )
        citem = gr.Dropdown(label="candidate")
        block = gr.Textbox(
            label="item block in the reranking prompt (features + trait)",
            lines=12,
        )
        go.click(run_filter, [fuser], [table, summary, block, citem])
        citem.change(show_block, [fuser, citem], [block])


# --- Rerank --------------------------------------------------------------------------


def show_rerank(user_id: str):
    if not user_id:
        return [], ""
    row = INDEX.rerank_rows.get(user_id)
    if row is None:
        return [], "_No reranking answer stored for this user._"
    if row.get("status") != "ok":
        return [], f"Reranking status for this user: `{row.get('status')}`."
    gt = row["gt_asin"]
    table = [
        [i + 1, _title(a), a, "yes" if a == gt else ""]
        for i, a in enumerate(row["ranking"])
    ]
    rank = row["ranking"].index(gt) + 1 if gt in row["ranking"] else None
    text = (
        f"Recorded LLM answer of run `{RUN.get('run_id', '?')}` (not re-run). "
        f"The ground truth landed at rank **{rank if rank else 'not ranked'}** "
        f"of {len(row['ranking'])}."
    )
    return table, text


def _rerank_tab():
    with gr.Tab("Rerank"):
        ruser = gr.Dropdown(choices=USERS, value=USERS[0], label="user id")
        rtable = gr.Dataframe(
            headers=["rank", "title", "parent_asin", "ground truth"],
            interactive=False,
            column_widths=["10%", "50%", "25%", "15%"],
            label="ranking of the recorded run",
        )
        rtext = gr.Markdown()
        ruser.change(show_rerank, [ruser], [rtable, rtext])
    return ruser, rtable, rtext


with gr.Blocks(title="CAIRO demo") as demo:
    gr.Markdown(_intro())
    with gr.Tabs():
        item, fields, traits = _extract_tab()
        puser, profile = _profile_tab()
        _filter_tab()
        ruser, rtable, rtext = _rerank_tab()

    # Fill the tabs with their first user or item on page load.
    demo.load(show_extract, [item], [fields, traits])
    demo.load(show_profile, [puser], [profile])
    demo.load(show_rerank, [ruser], [rtable, rtext])

if __name__ == "__main__":
    demo.launch()
