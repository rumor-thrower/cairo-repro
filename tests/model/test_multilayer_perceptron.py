import torch
from torch import nn

from cairo_repro.model.adafs import MultiLayerPerceptron


def linear_shapes(mlp: MultiLayerPerceptron) -> list[tuple[int, int]]:
    return [(block[0].in_features, block[0].out_features) for block in mlp.mlps]


def test_hidden_layers_chain_input_to_output_dims():
    mlp = MultiLayerPerceptron(8, [16, 4], dropout=0.0)
    assert linear_shapes(mlp) == [(8, 16), (16, 4)]
    assert isinstance(mlp.mlps[0][1], nn.BatchNorm1d)
    assert isinstance(mlp.mlps[0][2], nn.ReLU)
    assert isinstance(mlp.mlps[0][3], nn.Dropout)
    assert not hasattr(mlp, "out")


def test_output_layer_takes_last_embed_dim():
    mlp = MultiLayerPerceptron(8, [16, 4], dropout=0.0, output_layer=True)
    assert mlp.out.in_features == 4
    assert mlp.out.out_features == 1


def test_output_layer_with_empty_embed_dims_uses_input_dim():
    mlp = MultiLayerPerceptron(8, [], dropout=0.0, output_layer=True)
    assert len(mlp.mlps) == 0
    assert mlp.out.in_features == 8
    assert mlp.out.out_features == 1


def test_empty_embed_dims_without_output_layer_is_identity():
    mlp = MultiLayerPerceptron(8, [], dropout=0.0)
    assert len(mlp.mlps) == 0
    assert not hasattr(mlp, "out")
    x = torch.randn(3, 8)
    assert torch.equal(mlp(x), x)


def test_forward_output_shape_with_output_layer():
    mlp = MultiLayerPerceptron(8, [16, 4], dropout=0.0, output_layer=True).eval()
    assert mlp(torch.randn(5, 8)).shape == (5, 1)


def test_forward_output_shape_without_output_layer():
    mlp = MultiLayerPerceptron(8, [16, 4], dropout=0.0).eval()
    assert mlp(torch.randn(5, 8)).shape == (5, 4)


def test_state_dict_keys_match_layer_layout():
    mlp = MultiLayerPerceptron(8, [16], dropout=0.0, output_layer=True)
    keys = set(mlp.state_dict())
    assert keys == {
        "mlps.0.0.weight",
        "mlps.0.0.bias",
        "mlps.0.1.weight",
        "mlps.0.1.bias",
        "mlps.0.1.running_mean",
        "mlps.0.1.running_var",
        "mlps.0.1.num_batches_tracked",
        "out.weight",
        "out.bias",
    }
