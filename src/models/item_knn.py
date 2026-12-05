"""Item-based collaborative filtering with cosine similarity."""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

POPULARITY_TIE_BREAK = 1e-6  # small enough to never outweigh a real similarity


class ItemKNNRecommender:
    """Score a game by its similarity to the games the user played (weighted by confidence)."""

    def __init__(self, n_neighbors: int = 50) -> None:
        self.n_neighbors = n_neighbors
        self._train_matrix: csr_matrix | None = None
        self._item_similarity: csr_matrix | None = None
        self._popularity: np.ndarray | None = None

    def fit(self, train_matrix: csr_matrix) -> "ItemKNNRecommender":
        """Compute game-game cosine similarity, keeping each game's top neighbours."""
        self._train_matrix = train_matrix.tocsr()
        item_vectors = self._train_matrix.T.tocsr()          # rows = games, cols = users
        similarity = cosine_similarity(item_vectors, dense_output=True).astype(np.float32)
        np.fill_diagonal(similarity, 0.0)                    # a game is not its own neighbour
        self._item_similarity = _keep_top_neighbors(similarity, self.n_neighbors)
        players = np.diff(self._train_matrix.tocsc().indptr)
        self._popularity = players / max(players.max(), 1)
        return self

    def recommend(self, user_index: int, k: int) -> list[int]:
        """Top-k unplayed games for a user who is a row of the training matrix."""
        return self.recommend_for_vector(self._train_matrix[user_index], k)

    def recommend_for_vector(
        self, user_vector: csr_matrix, k: int, exclude: list[int] | None = None
    ) -> list[int]:
        """Top-k games for any (1 x n_games) vector, e.g. a brand-new user.

        `exclude` = game indices never to recommend; by default, every game in the vector.
        """
        scores = (user_vector @ self._item_similarity).toarray().ravel()
        scores = scores + POPULARITY_TIE_BREAK * self._popularity
        scores[user_vector.indices if exclude is None else exclude] = -np.inf  # never recommend played games
        top = np.argpartition(-scores, k)[:k]
        return [int(i) for i in top[np.argsort(-scores[top])]]

    def explain(self, user_vector: csr_matrix, game_index: int, top_n: int = 3) -> list[int]:
        """Played games that contributed most to recommending `game_index`, best first."""
        similarity_to_game = self._item_similarity[:, game_index].toarray().ravel()
        contributions = user_vector.toarray().ravel() * similarity_to_game
        best = np.argsort(-contributions)[:top_n]
        return [int(i) for i in best if contributions[i] > 0]


def _keep_top_neighbors(similarity: np.ndarray, n_neighbors: int) -> csr_matrix:
    """Zero out everything except each row's n largest values."""
    n_neighbors = min(n_neighbors, similarity.shape[1] - 1)
    top_columns = np.argpartition(-similarity, n_neighbors, axis=1)[:, :n_neighbors]
    rows = np.repeat(np.arange(similarity.shape[0]), n_neighbors)
    values = similarity[rows, top_columns.ravel()]
    keep = values > 0
    return csr_matrix(
        (values[keep], (rows[keep], top_columns.ravel()[keep])), shape=similarity.shape
    )
