import numpy as np
import pytest
import torch

from cairo_repro.model.adafs import AdaFSHard


@pytest.fixture(scope="module")
def loaded(oracle_dir):
    data = np.load(oracle_dir / "adafs_cat.npz")
    model = AdaFSHard(
        num_vec=6,
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        k=4,
        dropout=0.0,
        categorical_field_dims=[5, 4],
    )
    state = {
        name[len("state/") :]: torch.from_numpy(np.array(data[name]))
        for name in data.files
        if name.startswith("state/")
    }
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, data


def test_forward_matches_official_with_categorical(loaded):
    model, data = loaded
    with torch.no_grad():
        scores, mask = model(
            cat_field=torch.from_numpy(data["cat"]),
            vec_field=torch.from_numpy(data["vec"]),
            stage=1,
        )
    np.testing.assert_allclose(scores.numpy(), data["scores"], atol=1e-6)
    np.testing.assert_allclose(mask.numpy(), data["mask"], atol=1e-6)


def test_mask_covers_categorical_and_vector_fields(loaded):
    model, data = loaded
    with torch.no_grad():
        _, mask = model(
            cat_field=torch.from_numpy(data["cat"]),
            vec_field=torch.from_numpy(data["vec"]),
            stage=1,
        )
    assert mask.shape == (4, 8)  # 2 categorical + 6 vector
    assert ((mask > 0).sum(dim=1) == 4).all()


def test_offsets_separate_fields(loaded):
    model, _ = loaded
    assert model.emb.offsets.tolist() == [0, 5]
    assert model.emb.embedding.weight.shape == (9, 16)
