import pandas as pd

from movie_ncf.data import per_user_temporal_split, split_diagnostics


def test_per_user_temporal_split_keeps_each_user_and_time_order():
    rows = []
    for user in ["u1", "u2"]:
        for day in range(10):
            rows.append({"id": f"{user}_{day}", "user_id": user, "item_id": f"i{day}", "day": day, "rating": 3})
    frame = pd.DataFrame(rows)
    fit, val = per_user_temporal_split(frame, val_ratio=0.2, seed=7)
    diag = split_diagnostics(fit, val)
    assert len(fit) == 16
    assert len(val) == 4
    assert diag["unseen_val_users"] == 0
    assert diag["temporal_violations"] == 0
