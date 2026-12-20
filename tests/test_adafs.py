import numpy as np
import pytest
import torch

from cairo_repro.adafs import AdaFSHard


@pytest.fixture(scope="module")
def loaded(oracle_dir):
    data = np.load(oracle_dir / "adafs.npz")
    model = AdaFSHard(
        num_vec=6,
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        k=4,
        dropout=0.0,
    )
    state = {
        name[len("state/") :]: torch.from_numpy(np.array(data[name]))
        for name in data.files
        if name.startswith("state/")
    }
    model.load_state_dict(state, strict=True)  # names and shapes must match
    model.stage = 1  # search stage: the controller mask is applied
    model.eval()
    return model, data


def test_state_dict_loads_strictly(loaded):
    model, _ = loaded
    assert model.training is False


def test_forward_matches_official_scores_and_mask(loaded):
    model, data = loaded
    x = torch.from_numpy(data["input"])
    with torch.no_grad():
        scores, mask = model(vec_field=x)
    np.testing.assert_allclose(scores.numpy(), data["scores"], atol=1e-6)
    np.testing.assert_allclose(mask.numpy(), data["mask"], atol=1e-6)


def test_mask_keeps_k_features_per_row(loaded):
    model, data = loaded
    with torch.no_grad():
        _, mask = model(vec_field=torch.from_numpy(data["input"]))
    assert ((mask > 0).sum(dim=1) == 4).all()
    assert torch.allclose(mask.sum(dim=1), torch.ones(mask.shape[0]), atol=1e-6)


def test_kmax_pooling_returns_sorted_indices():
    from cairo_repro.adafs import kmax_pooling

    x = torch.tensor([[0.1, 0.4, 0.2, 0.3]])
    idx, vals = kmax_pooling(x, 2)
    assert idx.tolist() == [[1, 3]]
    assert vals.tolist()[0] == pytest.approx([0.4, 0.3])
