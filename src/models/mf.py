"""Matrix factorization recommender using TruncatedSVD."""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from src.config import RANDOM_STATE


class SVDRecommender:
    """Learn low-dimensional user and game vectors; score = user vector . game vector."""

    def __init__(self, n_components: int = 50) -> None:
        self.n_components = n_components
        self._train_matrix: csr_matrix | None = None
        self._user_factors: np.ndarray | None = None   # (n_users, n_components)
        self._game_factors: np.ndarray | None = None   # (n_components, n_games)

    def fit(self, train_matrix: csr_matrix) -> "SVDRecommender":
        """Factorise the training matrix."""
        self._train_matrix = train_matrix.tocsr()
        svd = TruncatedSVD(n_components=self.n_components, random_state=RANDOM_STATE)
        self._user_factors = svd.fit_transform(self._train_matrix)
        self._game_factors = svd.components_
        return self

    def recommend(self, user_index: int, k: int) -> list[int]:
        """Top-k unplayed games, best first."""
        scores = self._user_factors[user_index] @ self._game_factors
        scores[self._train_matrix[user_index].indices] = -np.inf   # never recommend played games
        top = np.argpartition(-scores, k)[:k]
        return [int(i) for i in top[np.argsort(-scores[top])]]
