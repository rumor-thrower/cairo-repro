"""Objective feature selector (AdaFS_hard, paper 4.2), vector features only.

Ported from the official `profiler/AdaFS/model.py` for vector features and the
controller-on stage (stage 1). Module and attribute names match the official
ones so that the official state dict loads with `strict=True`.
Categorical features are not ported yet.
"""

from __future__ import annotations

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
        self.mlps = nn.ModuleList()
        self.out_layer = output_layer
        for dim in embed_dims:
            self.mlps.append(
                nn.Sequential(
                    nn.Linear(input_dim, dim),
                    nn.BatchNorm1d(dim),
                    nn.ReLU(),
                    nn.Dropout(p=dropout),
                )
            )
            input_dim = dim
        if self.out_layer:
            self.out = nn.Linear(input_dim, 1)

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


def kmax_pooling(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices (sorted) and values of the k largest entries per row."""
    index = x.topk(k, dim=1)[1].sort(dim=1)[0]
    return index, x.gather(1, index)


class AdaFSHard(nn.Module):
    """Vector-feature AdaFS with hard top-k masking (inference)."""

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
    ):
        super().__init__()
        mlp_dims = [64, 16] if mlp_dims is None else mlp_dims
        self.num_vec = num_vec
        self.embed_dim = embed_dim
        self.k = k
        self.use_weight = use_weight
        self.re_weight = re_weight
        self.use_controller = controller
        # Official convention: -1 = not set, 0 = pretrain, 1 = search (mask applied).
        self.stage = -1
        self.vec_projections = nn.ModuleList(
            nn.Linear(vector_input_dim, embed_dim) for _ in range(num_vec)
        )
        self.mlp = MultiLayerPerceptron(
            num_vec * embed_dim, mlp_dims, dropout, output_layer=True
        )
        self.controller = Controller(num_vec * embed_dim, num_vec, dropout)
        self.BN = nn.BatchNorm1d(embed_dim)

    def forward(self, vec_field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """vec_field: (batch, num_vec, vector_input_dim).

        Returns (scores, mask). mask is None unless the controller is on and stage == 1.
        """
        embs = [
            self.vec_projections[i](vec_field[:, i, :]) for i in range(self.num_vec)
        ]
        field = torch.stack(embs, dim=2)  # (batch, embed_dim, num_vec)
        field = self.BN(field)

        mask = None
        if self.use_controller and self.stage == 1:
            weight = self.controller(field)  # (batch, num_vec)
            index, kw = kmax_pooling(weight, self.k)
            if self.re_weight:
                kw = kw / kw.sum(dim=1, keepdim=True)
            mask = torch.zeros_like(weight)
            mask = mask.scatter_(
                1, index, kw if self.use_weight else torch.ones_like(kw)
            )
            field = field * mask.unsqueeze(1)

        scores = torch.sigmoid(self.mlp(field.flatten(start_dim=1).float()).squeeze(1))
        return scores, mask
