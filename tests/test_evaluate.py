"""Tests for split, metrics and the popularity baseline."""
import pandas as pd
from scipy.sparse import csr_matrix

from src.evaluate import (
    evaluate_model, filter_active_users, per_user_holdout, precision_at_k, recall_at_k,
)
from src.models.baseline import PopularityRecommender


def _plays(n_users: int = 4, n_games: int = 10) -> pd.DataFrame:
    return pd.DataFrame([
        {"user_id": u, "game": f"g{g}", "hours": 1.0}
        for u in range(n_users) for g in range(n_games)
    ])


def test_metrics_worked_example():
    recommended, relevant = [5, 1, 9], {1, 7}
    assert precision_at_k(recommended, relevant, k=3) == 1 / 3
    assert recall_at_k(recommended, relevant, k=3) == 0.5


def test_filter_active_users():
    plays = pd.concat([_plays(1, 10), pd.DataFrame({"user_id": [99], "game": ["g0"], "hours": [1.0]})])
    assert set(filter_active_users(plays)["user_id"]) == {0}


def test_holdout_is_disjoint_complete_and_per_user():
    plays = _plays()
    train, test = per_user_holdout(plays)
    assert len(train) + len(test) == len(plays)
    assert not pd.merge(train, test, on=["user_id", "game"]).shape[0]
    assert (test.groupby("user_id").size() == 2).all()      # 20% of 10
    assert set(train["user_id"]) == set(test["user_id"])    # nobody fully hidden


def test_holdout_is_reproducible():
    a = per_user_holdout(_plays())[1]
    b = per_user_holdout(_plays())[1]
    assert a.equals(b)


def test_popularity_ranks_by_players_and_skips_played_games():
    # game 0: 3 players, game 1: 2, game 2: 1, game 3: 0
    train = csr_matrix([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0]])
    model = PopularityRecommender().fit(train)
    assert model.recommend(2, k=2) == [1, 3]   # user 2 already has games 0 and 2
    assert model.recommend(0, k=2) == [2, 3]


def test_evaluate_model_averages_over_users_with_test_items():
    train = csr_matrix([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0]])
    test = csr_matrix([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])  # user 2 has no test items
    result = evaluate_model(PopularityRecommender(), train, test, k=1)
    # k=1: both users 0 and 1 are recommended game 2. User 0 hits, user 1 misses.
    assert result["n_users"] == 2
    assert result["precision@1"] == 0.5
    assert result["recall@1"] == 0.5
    assert result["coverage"] == 1 / 4      # only game 2 ever recommended
