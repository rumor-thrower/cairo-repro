"""Gradio demo: the online filter of CAIRO, on an index built in advance.

The offline stage (structuring items, profiling users, training the AdaFS controller)
ran once and is stored in `index/`. This app only runs the online stage for a chosen
user: the controller keeps the objective features of each (user, item) pair, and the
subjective trait closest to the user is chosen. No LLM and no embedding model run here.
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from cairo_repro.output.index import load_index
from cairo_repro.pipeline.online import filter_user

INDEX_DIR = Path(__file__).resolve().parent / "index"
INDEX = load_index(INDEX_DIR)
RUN = INDEX.manifest["run"]
COUNTS = INDEX.manifest["counts"]
USERS = sorted(INDEX.samples)


def _intro() -> str:
    return (
        "# CAIRO: online filtering demo\n"
        "**Research reproduction, not the paper's results.** Candidates come from "
        "our own BPR-MF rule. The data are a small Amazon Reviews 2023 sample "
        f"(Video Games, {COUNTS['users']} users, {COUNTS['items']} items).\n\n"
        "**Offline, done in advance:** LLM structuring of items and users, "
        f"{COUNTS['traits']} subjective traits with BGE-M3 embeddings, and AdaFS "
        f"training (run `{RUN.get('run_id', '?')}`, seed {RUN.get('seed', '?')}). "
        "All of it is stored in the index.\n\n"
        "**Online, shown here:** for one user, the controller keeps the objective "
        "features of each item, and the trait closest to the user is chosen. "
        "Pick a user and press the button."
    )


def run_filter(user_id: str) -> tuple:
    if not user_id:
        return [], "Pick a user first.", "", gr.update(choices=[], value=None)
    f = filter_user(INDEX, user_id)
    rows = []
    for asin in f.candidates:
        rows.append(
            [
                f.titles.get(asin, asin),
                asin,
                ", ".join(f.features.get(asin, [])) or "(none kept)",
            ]
        )
    summary = (
        f"**User {user_id}**: {len(f.candidates)} candidates, online filtering took "
        f"{f.seconds * 1000:.1f} ms with no LLM call.\n\n"
        f"Ground truth (last interaction, shown for reference): "
        f"`{f.titles.get(f.gold, f.gold)}` (`{f.gold}`)"
    )
    choice = [(f.titles.get(a, a), a) for a in f.candidates]
    first = f.candidates[0] if f.candidates else None
    block = f.blocks.get(first, "") if first else ""
    return rows, summary, block, gr.update(choices=choice, value=first)


def show_block(user_id: str, asin: str) -> str:
    if not user_id or not asin:
        return ""
    return filter_user(INDEX, user_id).blocks.get(asin, "")


with gr.Blocks(title="CAIRO online filtering demo") as demo:
    gr.Markdown(_intro())
    with gr.Row():
        user = gr.Dropdown(choices=USERS, value=USERS[0], label="user id")
        go = gr.Button("Run online filter", variant="primary")
    summary = gr.Markdown()
    table = gr.Dataframe(
        headers=["title", "parent_asin", "objective features kept (AdaFS top-k)"],
        datatype=["str", "str", "str"],
        interactive=False,
        column_widths=["40%", "20%", "40%"],
        label="candidates of this user",
    )
    with gr.Row():
        item = gr.Dropdown(label="candidate")
    block = gr.Textbox(
        label="item block in the reranking prompt (kept features + chosen trait)",
        lines=12,
    )

    go.click(run_filter, [user], [table, summary, block, item])
    item.change(show_block, [user, item], [block])

if __name__ == "__main__":
    demo.launch()
