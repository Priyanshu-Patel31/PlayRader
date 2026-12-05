"""Tests for the SVD recommender."""
from scipy.sparse import csr_matrix

from src.models.mf import SVDRecommender

# Two clear taste groups: games {0,1,2} vs games {3,4,5}. User 4 hid game 2 / user 5 hid game 5.
TRAIN = csr_matrix([
    [1, 1, 1, 0, 0, 0],
    [1, 1, 1, 0, 0, 0],
    [1, 1, 1, 0, 0, 0],
    [0, 0, 0, 1, 1, 1],
    [1, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 0],
], dtype=float)


def test_recovers_hidden_taste_group_item():
    model = SVDRecommender(n_components=2).fit(TRAIN)
    assert model.recommend(4, k=1) == [2]
    assert model.recommend(5, k=1) == [5]


def test_never_recommends_played_games_and_returns_k_distinct():
    model = SVDRecommender(n_components=2).fit(TRAIN)
    for user in range(TRAIN.shape[0]):
        recs = model.recommend(user, k=3)
        assert len(set(recs)) == 3
        assert not set(recs) & set(TRAIN[user].indices)


def test_deterministic_with_fixed_seed():
    a = SVDRecommender(n_components=2).fit(TRAIN).recommend(4, k=3)
    b = SVDRecommender(n_components=2).fit(TRAIN).recommend(4, k=3)
    assert a == b
