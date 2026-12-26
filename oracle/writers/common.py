"""Setup shared by several writers: AdaFS args, rerank template, module stubs."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


def adafs_args(k: int = 4) -> SimpleNamespace:
    """Arguments of the official `AdaFS_hard` with the controller and BN on."""
    return SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=k, useWeight=True, reWeight=True
    )


def read_rerank_template(official: Path) -> str:
    """The official rerank prompt with the domain fixed to "Video Games"."""
    template = (official / "prompts" / "rerank.txt").read_text(encoding="utf-8")
    return template.replace("{dataset_domain}", "Video Games")


@contextmanager
def patched(module, **attrs):
    """Replace attributes of an official module, and restore them on exit."""
    original = {name: getattr(module, name) for name in attrs}
    for name, value in attrs.items():
        setattr(module, name, value)
    try:
        yield
    finally:
        for name, value in original.items():
            setattr(module, name, value)
