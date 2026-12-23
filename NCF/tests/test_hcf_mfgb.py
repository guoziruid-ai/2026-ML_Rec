import numpy as np
import pandas as pd
import torch

from movie_ncf.hcf_mfgb import (
    HCFMetaFeatureBuilder,
    assign_temporal_folds,
    fit_svdpp,
    predict_svdpp,
)


def toy_data():
    rows = []
    genres = ["Drama|Comedy", "Action|Adventure", "Drama", "Comedy|Romance", "Action|Drama", "Thriller"]
    for user in range(1, 5):
        for day in range(1, 11):
            item = ((user + day - 2) % 6) + 1
            rows.append({
                "id": len(rows) + 1,
                "user_id": user,
                "item_id": item,
                "day": day,
                "rating": float((user + day) % 5 + 1),
                "gender": "M" if user % 2 else "F",
                "age_group": 1 if user < 3 else 2,
                "occupation": user,
                "year": 1990 + (item % 4) * 10,
                "genres": genres[item - 1],
            })
    frame = pd.DataFrame(rows)
    users = pd.DataFrame({
        "user_id": [1, 2, 3, 4],
        "gender": ["M", "F", "M", "F"],
        "age_group": [1, 1, 2, 2],
        "occupation": [1, 2, 3, 4],
    })
    items = pd.DataFrame({
        "item_id": [1, 2, 3, 4, 5, 6],
        "year": [1990, 2000, 2010, 2020, 1995, 2005],
        "genres": genres,
    })
    return frame, users, items


def test_temporal_folds_keep_same_user_day_together_and_ordered():
    frame, _, _ = toy_data()
    # Add a second event on each user-day to verify day groups stay intact.
    duplicate = frame.copy()
    duplicate["id"] += frame["id"].max()
    duplicate["rating"] = 3.0
    frame = pd.concat([frame, duplicate], ignore_index=True)
    folds = assign_temporal_folds(frame, n_folds=5)
    check = frame.assign(fold=folds).groupby(["user_id", "day"])["fold"].nunique()
    assert (check == 1).all()
    for _, group in frame.assign(fold=folds).groupby("user_id"):
        day_fold = group.groupby("day")["fold"].first().sort_index().to_numpy()
        assert np.all(np.diff(day_fold) >= 0)


def test_meta_features_exclude_same_day_and_later_ratings():
    frame, users, items = toy_data()
    builder = HCFMetaFeatureBuilder(users, items, n_clusters=3, seed=42)
    prefix = frame[frame["day"] <= 5].copy().reset_index(drop=True)
    target = frame[frame["day"] == 5].copy().reset_index(drop=True)
    ncf = np.full(len(target), 3.5, dtype=np.float32)
    svdpp = np.full(len(target), 3.6, dtype=np.float32)

    x1 = builder.transform(prefix, target, ncf, svdpp)
    changed = prefix.copy()
    changed.loc[changed["day"] >= 5, "rating"] = 1.0
    x2 = builder.transform(changed, target, ncf, svdpp)

    # Every day-5 target sees only days 1..4, not same-day or future history.
    np.testing.assert_allclose(x1.to_numpy(), x2.to_numpy(), rtol=0, atol=1e-6)
    assert (x1["user_count"] == 4).all()
    assert np.allclose(x1["user_count_log"], np.log1p(4))
    assert np.isfinite(x1.to_numpy()).all()


def test_svdpp_fit_and_prediction_are_finite_and_bounded():
    frame, users, items = toy_data()
    train = frame[frame["day"] <= 8].reset_index(drop=True)
    target = frame[frame["day"] > 8].reset_index(drop=True)
    fitted = fit_svdpp(
        train,
        users,
        items,
        device=torch.device("cpu"),
        factors=4,
        epochs=2,
        learning_rate=0.005,
        regularization=0.05,
        seed=42,
        log_every=0,
    )
    prediction = predict_svdpp(fitted, target)
    assert prediction.shape == (len(target),)
    assert np.isfinite(prediction).all()
    assert ((prediction >= 1.0) & (prediction <= 5.0)).all()
