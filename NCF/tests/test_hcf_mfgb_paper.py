import numpy as np
import pandas as pd
import torch

from movie_ncf.hcf_mfgb_paper import (
    PAPER_FEATURE_COLUMNS,
    PaperMetaClusters,
    TorchSVDPP,
    assign_user_temporal_folds,
    build_paper_features,
    fit_torch_svdpp,
    predict_torch_svdpp,
)


def tiny_data():
    users = pd.DataFrame({
        "user_id": [1, 2, 3, 4, 5, 6],
        "gender": ["M", "F", "M", "F", "M", "F"],
        "age_group": [18, 25, 35, 18, 25, 35],
        "occupation": [0, 1, 2, 0, 1, 2],
    })
    items = pd.DataFrame({
        "item_id": [10, 11, 12, 13, 14, 15],
        "genres": ["A|B", "A", "B", "C", "A|C", "B|C"],
    })
    rows = []
    rid = 0
    for u in range(1, 7):
        for d in range(1, 6):
            rows.append({
                "id": rid, "user_id": u, "item_id": 9 + d,
                "day": d, "rating": float(1 + ((u + d) % 5)),
            })
            rid += 1
    return pd.DataFrame(rows), users, items


def test_svdpp_forward_backward_and_predict():
    frame, users, items = tiny_data()
    fitted = fit_torch_svdpp(
        frame, torch.device("cpu"), factors=8, epochs=2,
        learning_rate=0.003, regularization=0.005, log_every=1,
    )
    pred = predict_torch_svdpp(fitted, frame.iloc[:4])
    assert pred.shape == (4,)
    assert np.isfinite(pred).all()
    assert ((pred >= 1) & (pred <= 5)).all()


def test_user_temporal_folds_keep_same_day_together_and_ordered():
    frame, _, _ = tiny_data()
    folds = assign_user_temporal_folds(frame, n_folds=5)
    work = frame.assign(fold=folds)
    for _, group in work.groupby("user_id"):
        by_day = group.groupby("day")["fold"].nunique()
        assert (by_day == 1).all()
        day_fold = group.groupby("day")["fold"].first()
        assert day_fold.is_monotonic_increasing


def test_paper_features_have_only_six_paper_inputs_and_are_finite():
    frame, users, items = tiny_data()
    clusters = PaperMetaClusters(5, 42).fit(users, items)
    prefix = frame[frame.day <= 3].copy()
    query = frame[frame.day > 3].copy()
    # A short CPU SVD++ model is enough to test feature wiring.
    fitted = fit_torch_svdpp(
        prefix, torch.device("cpu"), factors=8, epochs=2,
        learning_rate=0.003, regularization=0.005, log_every=2,
    )
    pred = predict_torch_svdpp(fitted, query)
    features = build_paper_features(prefix, query, users, items, clusters, pred)
    assert list(features.columns) == PAPER_FEATURE_COLUMNS
    assert features.shape == (len(query), 6)
    assert np.isfinite(features.to_numpy()).all()


def test_target_labels_do_not_enter_similarity_features():
    frame, users, items = tiny_data()
    clusters = PaperMetaClusters(5, 42).fit(users, items)
    prefix = frame[frame.day <= 3].copy()
    query = frame[frame.day > 3].copy()
    pred = np.full(len(query), 3.5, dtype=np.float32)
    first = build_paper_features(prefix, query, users, items, clusters, pred)
    altered = query.copy()
    altered["rating"] = 6.0 - altered["rating"]
    second = build_paper_features(prefix, altered, users, items, clusters, pred)
    np.testing.assert_allclose(first.to_numpy(), second.to_numpy(), atol=1e-7)
