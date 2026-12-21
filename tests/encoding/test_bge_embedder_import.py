import builtins

import pytest

from cairo_repro.encoding.embedding import BGEM3Embedder


def test_missing_flagembedding_raises_clear_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "FlagEmbedding":
            raise ImportError("no FlagEmbedding")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="requirements-embed.txt"):
        BGEM3Embedder()
