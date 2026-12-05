"""Popularity baseline: recommend the games with the most distinct players."""
import numpy as np
from scipy.sparse import csr_matrix


class PopularityRecommender:
    """Same recommendations for everyone, minus games the user already played."""

    def __init__(self) -> None:
        self._train_matrix: csr_matrix | None = None
        self._games_by_popularity: np.ndarray | None = None

    def fit(self, train_matrix: csr_matrix) -> "PopularityRecommender":
        """Rank games by number of players (not hours, so heavy players don't dominate)."""
        self._train_matrix = train_matrix
        players_per_game = np.diff(train_matrix.tocsc().indptr)
        # stable sort + reversed => most popular first, ties broken by lower index
        self._games_by_popularity = np.argsort(-players_per_game, kind="stable")
        return self

    def recommend(self, user_index: int, k: int) -> list[int]:
        """Top-k popular games the user has not played in the training data."""
        return self.recommend_for_vector(self._train_matrix[user_index], k)

    def recommend_for_vector(self, user_vector: csr_matrix, k: int) -> list[int]:
        """Same, for any (1 x n_games) vector, e.g. a brand-new user."""
        played = set(user_vector.indices)
        recommendations = []
        for game_index in self._games_by_popularity:
            if game_index not in played:
                recommendations.append(int(game_index))
                if len(recommendations) == k:
                    break
        return recommendations
