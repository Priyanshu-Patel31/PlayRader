"""Tests for the item-based KNN recommender."""
from scipy.sparse import csr_matrix

from src.models.item_knn import ItemKNNRecommender

# rows = users, cols = games: 0=Portal, 1=Portal2, 2=Dota, 3=Unplayed
TRAIN = csr_matrix([
    [1, 1, 0, 0],   # user 0
    [1, 1, 0, 0],   # user 1
    [1, 0, 0, 0],   # user 2: played Portal only
    [0, 0, 1, 0],   # user 3: Dota only
])


def test_similar_game_is_recommended_first():
    model = ItemKNNRecommender(n_neighbors=2).fit(TRAIN)
    assert model.recommend(2, k=1) == [1]        # Portal -> Portal 2


def test_never_recommends_played_games():
    model = ItemKNNRecommender(n_neighbors=2).fit(TRAIN)
    for user in range(TRAIN.shape[0]):
        played = set(TRAIN[user].indices)
        assert not set(model.recommend(user, k=2)) & played


def test_returns_k_distinct_items_even_without_neighbors():
    model = ItemKNNRecommender(n_neighbors=2).fit(TRAIN)
    recs = model.recommend(3, k=2)               # Dota has no neighbours at all
    assert len(recs) == len(set(recs)) == 2


def test_confidence_weights_change_ranking():
    # user 0 loves game 0 (weight 5), likes game 1 weakly (weight 1).
    train = csr_matrix([[5, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=float)
    model = ItemKNNRecommender(n_neighbors=3).fit(train)
    assert model.recommend(0, k=1) == [2]        # neighbour of the heavily-played game


def test_explain_points_to_the_played_games_that_drove_the_recommendation():
    # user played Portal (0); Portal 2 (1) is recommended because of Portal, not because of Dota (2)
    model = ItemKNNRecommender(n_neighbors=3).fit(TRAIN)
    user_vector = csr_matrix([[1.0, 0.0, 1.0, 0.0]])
    assert model.explain(user_vector, game_index=1) == [0]


def test_explain_never_lists_unplayed_or_zero_contribution_games():
    model = ItemKNNRecommender(n_neighbors=3).fit(TRAIN)
    user_vector = csr_matrix([[0.0, 0.0, 1.0, 0.0]])        # only Dota, unrelated to Portal 2
    assert model.explain(user_vector, game_index=1) == []
