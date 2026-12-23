import numpy as np
import pandas as pd
import pytest

from movie_ncf.history import HistoryFeatures


def toy_data():
    frame = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e", "f"],
            "user_id": ["u1", "u1", "u1", "u2", "u1", "u2"],
            "item_id": ["i1", "i2", "i2", "i2", "i3", "i1"],
            "day": [1, 2, 2, 1, 4, 5],
            "rating": [5.0, 1.0, 4.0, 2.0, 3.0, 4.0],
        }
    )
    genres = np.asarray(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 1],
            [1, 0, 0],
        ],
        dtype=np.float32,
    )
    return frame, genres


@pytest.mark.parametrize(
    ("mode", "expected_width"), [("counts", 2), ("stats", 6), ("genre", 9)]
)
def test_history_dimensions_and_finite(mode, expected_width):
    frame, genres = toy_data()
    history = HistoryFeatures(mode).fit(frame, genres)
    result = history.transform(frame, genres, training=True)
    assert result.shape == (len(frame), expected_width)
    assert np.isfinite(result).all()


def test_strictly_prior_day_excludes_current_and_same_day_rows():
    frame, genres = toy_data()
    history = HistoryFeatures("stats").fit(frame, genres)
    features = history.transform(frame, genres, training=True)

    expected_one_event = np.log1p(1.0) / np.log(101.0)
    # u1's day-2 records both see only u1's day-1 record.
    assert features[1, 0] == pytest.approx(expected_one_event)
    assert features[2, 0] == pytest.approx(expected_one_event)
    # The day-2 item i2 also sees only the other user's day-1 i2 rating.
    assert features[1, 3] == pytest.approx(expected_one_event)
    assert features[2, 3] == pytest.approx(expected_one_event)
    # Day-1 rows have no strictly earlier history.
    assert features[0, 0] == 0.0
    assert features[0, 3] == 0.0


def test_future_ratings_cannot_change_earlier_query_features():
    frame, genres = toy_data()
    query = frame.loc[[1, 2], ["id", "user_id", "item_id", "day"]].copy()

    original = HistoryFeatures("genre").fit(frame, genres)
    before = original.transform(query, genres[[1, 2]])

    changed = frame.copy()
    changed.loc[changed["day"] > 2, "rating"] = 1.0
    modified = HistoryFeatures("genre").fit(changed, genres)
    after = modified.transform(query, genres[[1, 2]])

    np.testing.assert_allclose(before, after, rtol=0, atol=1e-7)


def test_query_labels_are_never_used_and_can_be_absent():
    frame, genres = toy_data()
    history = HistoryFeatures("genre").fit(frame, genres)
    query = frame.iloc[[1, 4]].copy()
    with_label = history.transform(query, genres[[1, 4]])
    without_label = history.transform(query.drop(columns="rating"), genres[[1, 4]])
    changed_label = query.copy()
    changed_label["rating"] = [5.0, 1.0]
    altered_label = history.transform(changed_label, genres[[1, 4]])

    np.testing.assert_array_equal(with_label, without_label)
    np.testing.assert_array_equal(with_label, altered_label)


def test_same_day_fit_rows_are_not_visible_to_validation_query():
    frame, genres = toy_data()
    history = HistoryFeatures("counts").fit(frame, genres)
    query = pd.DataFrame(
        {
            "id": ["q1", "q2"],
            "user_id": ["u1", "u1"],
            "item_id": ["i2", "i2"],
            "day": [2, 3],
        }
    )
    query_genres = np.asarray([[0, 1, 0], [0, 1, 0]], dtype=np.float32)
    result = history.transform(query, query_genres)
    one_event = np.log1p(1.0) / np.log(101.0)
    # day=2 excludes all day=2 fit events; day=3 includes them.
    assert result[0, 0] == pytest.approx(one_event)
    assert result[0, 1] == pytest.approx(one_event)
    assert result[1, 0] > result[0, 0]
    assert result[1, 1] > result[0, 1]


def test_unseen_user_and_item_have_zero_counts():
    frame, genres = toy_data()
    history = HistoryFeatures("genre").fit(frame, genres)
    query = pd.DataFrame(
        {"id": ["q"], "user_id": ["unknown-u"], "item_id": ["unknown-i"], "day": [10]}
    )
    result = history.transform(query, np.zeros((1, genres.shape[1]), dtype=np.float32))
    assert result[0, 0] == 0.0
    assert result[0, 3] == 0.0
    assert np.isfinite(result).all()


def test_fit_order_does_not_change_temporal_features():
    frame, genres = toy_data()
    first = HistoryFeatures("genre").fit(frame, genres)
    expected = first.transform(frame, genres, training=True)

    order = np.asarray([5, 2, 0, 4, 1, 3])
    shuffled_frame = frame.iloc[order].reset_index(drop=True)
    shuffled_genres = genres[order]
    second = HistoryFeatures("genre").fit(shuffled_frame, shuffled_genres)
    shuffled_result = second.transform(shuffled_frame, shuffled_genres, training=True)

    expected_by_id = dict(zip(frame["id"], expected))
    for row, identifier in enumerate(shuffled_frame["id"]):
        np.testing.assert_allclose(
            shuffled_result[row], expected_by_id[identifier], rtol=0, atol=1e-7
        )


@pytest.mark.parametrize("mode", ["counts", "stats", "genre"])
def test_temporal_history_serialization_roundtrip(mode):
    frame, genres = toy_data()
    history = HistoryFeatures(mode).fit(frame, genres)
    before = history.transform(frame, genres, training=True)
    restored = HistoryFeatures.from_dict(history.to_dict())
    after = restored.transform(frame, genres, training=True)
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-7)


def test_legacy_loo_state_fails_loudly_instead_of_silently_reusing_leaky_features():
    legacy = {
        "mode": "genre",
        "alpha": 20.0,
        "total": [2, 7.0, 25.0],
        "tables": {},
        "genre_tables": {},
    }
    with pytest.raises(ValueError, match="non-temporal LOO"):
        HistoryFeatures.from_dict(legacy)


def test_invalid_day_and_invalid_alpha_are_rejected():
    frame, genres = toy_data()
    with pytest.raises(ValueError, match="alpha"):
        HistoryFeatures("stats", alpha=0)
    history = HistoryFeatures("stats").fit(frame, genres)
    query = frame.iloc[:1].copy()
    query["day"] = np.nan
    with pytest.raises(ValueError, match="finite numeric day"):
        history.transform(query, genres[:1])
