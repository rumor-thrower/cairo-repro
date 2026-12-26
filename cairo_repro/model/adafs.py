"""Objective feature selector (AdaFS_hard, paper 4.2), categorical and vector.

Ported from the official `profiler/AdaFS/model.py`. Module and attribute names match
the official ones, so the official state dict loads with `strict=True`.
Categorical features use one embedding table with per-field offsets. Vector features
use one linear projection each. Features are concatenated in the order
categorical, then vector. Training is in `cairo_repro.model.train`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


class MultiLayerPerceptron(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dims: list[int],
        dropout: float,
        output_layer: bool = False,
    ):
        super().__init__()
        in_dims = [input_dim, *embed_dims[:-1]]
        self.mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(d_in, d_out),
                nn.BatchNorm1d(d_out),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            )
            for d_in, d_out in zip(in_dims, embed_dims)
        )
        self.out_layer = output_layer
        if self.out_layer:
            out_dim = embed_dims[-1] if embed_dims else input_dim
            self.out = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.mlps:
            x = layer(x)
        if self.out_layer:
            x = self.out(x)
        return x


class Controller(nn.Module):
    """Softmax over the features, computed from the flattened field."""

    def __init__(self, input_dim: int, num_features: int, dropout: float):
        super().__init__()
        self.mlp = MultiLayerPerceptron(input_dim, [num_features], dropout)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.mlp(field.flatten(start_dim=1).float()), dim=1)


class EMB(nn.Module):
    """One embedding table for all categorical fields, with a per-field offset."""

    def __init__(self, field_dims: Sequence[int], embed_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(sum(field_dims), embed_dim)
        self.offsets = np.array((0, *np.cumsum(field_dims)[:-1]), dtype=np.int64)
        nn.init.xavier_uniform_(self.embedding.weight.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, num_cat) of category ids. Returns (batch, embed_dim, num_cat)."""
        x = x + x.new_tensor(self.offsets).unsqueeze(0)
        return self.embedding(x).transpose(1, 2)


def kmax_pooling(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices (sorted) and values of the k largest entries per row."""
    index = x.topk(k, dim=1)[1].sort(dim=1)[0]
    return index, x.gather(1, index)


# Official stage convention (-1 = not set); the mask is only produced in SEARCH.
PRETRAIN = 0
SEARCH = 1


class AdaFSHard(nn.Module):
    """AdaFS with hard top-k masking over categorical and vector features."""

    def __init__(
        self,
        num_vec: int,
        vector_input_dim: int,
        embed_dim: int = 16,
        mlp_dims: list[int] | None = None,
        k: int = 4,
        dropout: float = 0.2,
        use_weight: bool = True,
        re_weight: bool = True,
        controller: bool = True,
        categorical_field_dims: Sequence[int] = (),
    ):
        super().__init__()
        mlp_dims = [64, 16] if mlp_dims is None else mlp_dims
        self.num_cat = len(categorical_field_dims)
        self.num_vec = num_vec
        self.num_total = self.num_cat + num_vec
        self.embed_dim = embed_dim
        self.k = k
        self.use_weight = use_weight
        self.re_weight = re_weight
        self.use_controller = controller
        if self.num_cat > 0:
            self.emb = EMB(categorical_field_dims, embed_dim)
        self.vec_projections = nn.ModuleList(
            nn.Linear(vector_input_dim, embed_dim) for _ in range(num_vec)
        )
        self.mlp = MultiLayerPerceptron(
            self.num_total * embed_dim, mlp_dims, dropout, output_layer=True
        )
        self.controller = Controller(
            self.num_total * embed_dim, self.num_total, dropout
        )
        self.BN = nn.BatchNorm1d(embed_dim)

    def _embed_fields(
        self, cat_field: torch.Tensor | None, vec_field: torch.Tensor | None
    ) -> list[torch.Tensor]:
        """Returns one embedding per present field group, to be concatenated."""
        features = []
        if cat_field is not None and self.num_cat > 0:
            features.append(self.emb(cat_field.long()))
        if vec_field is not None and self.num_vec > 0:
            embs = [
                self.vec_projections[i](vec_field[:, i, :]) for i in range(self.num_vec)
            ]
            features.append(torch.stack(embs, dim=2))
        return features

    def _apply_controller(
        self, field: torch.Tensor, stage: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns (field, mask); the mask is None unless the controller runs."""
        if not (self.use_controller and stage == SEARCH):
            return field, None
        weight = self.controller(field)
        index, kw = kmax_pooling(weight, self.k)
        if self.re_weight:
            kw = kw / kw.sum(dim=1, keepdim=True)
        mask = torch.zeros_like(weight)
        mask = mask.scatter_(1, index, kw if self.use_weight else torch.ones_like(kw))
        return field * mask.unsqueeze(1), mask

    def forward(
        self,
        cat_field: torch.Tensor | None = None,
        vec_field: torch.Tensor | None = None,
        stage: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns (scores, mask).

        `stage` follows the official convention: -1 = not set, 0 = pretrain,
        1 = search. The mask is returned only when the controller is on and
        `stage == 1`. Callers pass it on every call; nothing is stored on the model.
        """
        features = self._embed_fields(cat_field, vec_field)
        field = torch.cat(features, dim=2)  # (batch, embed_dim, num_total)
        field = self.BN(field)
        field, mask = self._apply_controller(field, stage)

        scores = torch.sigmoid(self.mlp(field.flatten(start_dim=1).float()).squeeze(1))
        return scores, mask
