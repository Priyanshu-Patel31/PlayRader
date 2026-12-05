"""Small tests for cleaning and feature building."""
import numpy as np
import pandas as pd

from src.data import clean, find_near_duplicate_names
from src.features import (
    GamePercentileScaler, build_id_maps, build_user_game_matrix, log_confidence,
)


def _raw() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id":  [1, 1, 1, 1, 2, 2, 3],
        "game":     ["A", "A", "B", "B", "A", "A", "B"],
        "behavior": ["purchase", "play", "purchase", "play", "purchase", "play", "purchase"],
        "value":    [1.0, 10.0, 1.0, 2.0, 1.0, 30.0, 1.0],
    })


def test_clean_removes_purchase_rows_and_purchase_only_users():
    plays = clean(_raw())
    assert len(plays) == 3
    assert 3 not in plays["user_id"].values        # user 3 only purchased
    assert (plays["hours"] != 1.0).all()


def test_clean_handles_duplicates():
    raw = pd.concat([_raw(), pd.DataFrame({
        "user_id": [1, 1, 1], "game": ["A", "A", "A"],
        "behavior": ["play"] * 3, "value": [10.0, 10.0, 5.0]})])
    plays = clean(raw)
    assert not plays.duplicated(["user_id", "game"]).any()
    # exact copy of 10.0 dropped, 5.0 summed -> 15.0 (not 25.0)
    assert plays.loc[(plays.user_id == 1) & (plays.game == "A"), "hours"].item() == 15.0


def test_near_duplicate_names():
    found = find_near_duplicate_names(pd.Series(["Left 4 Dead 2", "Left 4 Dead 2!", "Portal"]))
    assert list(found.values()) == [["Left 4 Dead 2", "Left 4 Dead 2!"]]


def test_log_confidence_is_zero_at_zero_hours():
    assert log_confidence(pd.Series([0.0, np.e - 1])).tolist() == [0.0, 1.0]


def test_percentile_scaler_fit_on_train_only():
    train = pd.DataFrame({"game": ["A"] * 4, "hours": [1.0, 2.0, 3.0, 4.0]})
    test = pd.DataFrame({"game": ["A", "A", "Z"], "hours": [3.0, 100.0, 5.0]})
    scores = GamePercentileScaler().fit(train).transform(test)
    assert scores.tolist() == [0.625, 1.0, 0.5]    # equal-rank, above all, unseen game


def test_matrix_shape_and_values():
    plays = clean(_raw())
    maps = build_id_maps(plays)
    matrix = build_user_game_matrix(plays, maps, "hours")
    assert matrix.shape == (2, 2)
    assert matrix[maps.user_to_index[2], maps.game_to_index["A"]] == 30.0
    assert matrix[maps.user_to_index[2], maps.game_to_index["B"]] == 0.0
