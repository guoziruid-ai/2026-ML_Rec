import numpy as np
import pandas as pd
import pytest
import torch

from movie_ncf.data import FeatureProcessor
from movie_ncf.model import HybridNeuMF


CARDINALITIES = {
    "user_id": 6, "item_id": 7, "gender": 3, "age_group": 4,
    "occupation": 5, "year": 4, "genres": 3, "decade": 3, "history": 0,
}


def make_batch(n=5, temporal=True):
    ids = torch.arange(n) % 4 + 1
    batch = {
        "user_id": ids,
        "item_id": ids + 1,
        "gender": ids % 2 + 1,
        "age_group": ids % 3 + 1,
        "occupation": ids % 4 + 1,
        "year": ids % 3 + 1,
        "genres": torch.randint(0, 2, (n, 3)).float(),
        "day": torch.linspace(-1, 1, n).view(-1, 1),
    }
    if temporal:
        batch["time_bucket"] = torch.arange(n) % 4
        batch["user_day_dev"] = torch.linspace(-0.5, 0.5, n)
    return batch


def make_frames():
    fit = pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "user_id": [10, 10, 20, 20, 30, 30],
        "item_id": [100, 101, 100, 102, 101, 103],
        "day": [0, 10, 20, 30, 40, 50],
        "rating": [3., 4., 2., 5., 3., 4.],
        "gender": ["M", "M", "F", "F", "M", "M"],
        "age_group": ["A", "A", "B", "B", "A", "A"],
        "occupation": ["X", "X", "Y", "Y", "X", "X"],
        "year": [2000, 2001, 2000, 2002, 2001, 2002],
        "genres": ["Action", "Comedy", "Action", "Drama", "Comedy", "Drama"],
    })
    users = pd.DataFrame({
        "user_id": [10, 20, 30], "gender": ["M", "F", "M"],
        "age_group": ["A", "B", "A"], "occupation": ["X", "Y", "X"],
    })
    items = pd.DataFrame({
        "item_id": [100, 101, 102, 103], "year": [2000, 2001, 2002, 2002],
        "genres": ["Action", "Comedy", "Drama", "Drama"],
    })
    return fit, users, items


@pytest.mark.parametrize("architecture", ["mf_only", "mf_residual", "gated_mf_residual", "nfm_bi_residual"])
def test_temporal_architectures_forward_and_backward(architecture):
    temporal = {"enabled": True, "num_bins": 4, "scale_days": 365.0, "beta": 0.5}
    model = HybridNeuMF(
        CARDINALITIES, embedding_dim=8, hidden_dims=(16, 8), dropout=0.0,
        architecture=architecture, preprocessing={"history_mode": "none"},
        temporal_bias=temporal,
    )
    batch = make_batch()
    pred = model(batch)
    assert pred.shape == (5,)
    assert torch.isfinite(pred).all()
    pred.square().mean().backward()
    assert model.global_time_bias.weight.grad is not None
    assert model.user_drift.weight.grad is not None
    assert model.item_time_bias.weight.grad is not None


def test_temporal_bias_is_zero_initialized_and_additive():
    model = HybridNeuMF(
        CARDINALITIES, embedding_dim=4, hidden_dims=(8,), dropout=0.0,
        architecture="mf_only", temporal_bias={"enabled": True, "num_bins": 4},
    )
    assert torch.count_nonzero(model.global_time_bias.weight) == 0
    assert torch.count_nonzero(model.user_drift.weight) == 0
    assert torch.count_nonzero(model.item_time_bias.weight) == 0
    batch = make_batch()
    model.eval()
    with torch.no_grad():
        before = model(batch)
        model.global_time_bias.weight[1, 0] = 0.25
        after = model(batch)
    expected = (batch["time_bucket"] == 1).float() * 0.25
    torch.testing.assert_close(after - before, expected)


def test_gated_residual_starts_near_mf():
    model = HybridNeuMF(
        CARDINALITIES, embedding_dim=8, hidden_dims=(16, 8), dropout=0.0,
        architecture="gated_mf_residual", temporal_bias={"enabled": True, "num_bins": 4, "gate_init_bias": -4.0},
    )
    batch = make_batch()
    model.eval()
    with torch.no_grad():
        user = batch["user_id"]
        item = batch["item_id"]
        mf = model.global_mean + model.user_bias(user).squeeze(-1) + model.item_bias(item).squeeze(-1)
        mf = mf + model._temporal_offset(batch, user, item)
        mf = mf + (model.user_mlp(user) * model.item_mlp(item)).sum(-1)
        pred = model(batch)
    # Residual output is deliberately small at initialization; the gate is < 2%.
    assert torch.max(torch.abs(pred - mf)).item() < 0.1


def test_feature_processor_temporal_fit_uses_fit_rows_only_and_clamps_future():
    fit, users, items = make_frames()
    temporal_cfg = {"enabled": True, "num_bins": 3, "scale_days": 100.0, "beta": 0.5}
    processor = FeatureProcessor({"history_mode": "none"}, temporal_bias=temporal_cfg).fit(fit, users, items)
    assert processor.global_mean_day == pytest.approx(25.0)
    assert processor.user_mean_day["10"] == pytest.approx(5.0)
    val = fit.iloc[[0]].copy()
    val.loc[:, "day"] = 1000
    transformed = processor.transform(val)
    assert transformed["time_bucket"].item() == 2
    assert transformed["user_day_dev"].item() > 0
    # The validation row must not change fitted means or bin edges.
    assert processor.global_mean_day == pytest.approx(25.0)
    assert processor.user_mean_day["10"] == pytest.approx(5.0)


def test_feature_processor_temporal_round_trip(tmp_path):
    fit, users, items = make_frames()
    processor = FeatureProcessor(
        {"history_mode": "none"},
        temporal_bias={"enabled": True, "num_bins": 4, "scale_days": 365.0, "beta": 0.5},
    ).fit(fit, users, items)
    path = tmp_path / "processor.json"
    processor.save(path)
    restored = FeatureProcessor.load(path)
    a = processor.transform(fit.iloc[[0, 2]])
    b = restored.transform(fit.iloc[[0, 2]])
    np.testing.assert_array_equal(a["time_bucket"], b["time_bucket"])
    np.testing.assert_allclose(a["user_day_dev"], b["user_day_dev"])


def test_legacy_model_parameter_counts_unchanged():
    c = {"user_id": 6041, "item_id": 3628, "gender": 3, "age_group": 8,
         "occupation": 22, "year": 82, "genres": 18, "history": 24}
    expected = {"neumf": 657340, "shared_neumf": 347932, "mf_residual": 347900}
    for architecture, count in expected.items():
        model = HybridNeuMF(c, architecture=architecture, preprocessing={"history_mode": "genre"})
        assert sum(p.numel() for p in model.parameters()) == count
