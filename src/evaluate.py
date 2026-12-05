"""Train/test split and ranking metrics (Precision@K, Recall@K, coverage)."""
from typing import Protocol

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.config import K, RANDOM_STATE

MIN_GAMES_PER_USER = 5
TEST_FRACTION = 0.2


class Recommender(Protocol):
    """Interface every model follows (like a Java interface)."""
    def fit(self, train_matrix: csr_matrix) -> "Recommender": ...
    def recommend(self, user_index: int, k: int) -> list[int]: ...


# ---------- Split ----------

def filter_active_users(plays: pd.DataFrame, min_games: int = MIN_GAMES_PER_USER) -> pd.DataFrame:
    """Keep only users who played at least `min_games` games."""
    games_per_user = plays.groupby("user_id")["game"].transform("nunique")
    return plays[games_per_user >= min_games].reset_index(drop=True)


def per_user_holdout(
    plays: pd.DataFrame, test_fraction: float = TEST_FRACTION, seed: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hide `test_fraction` of each user's games (at least 1) as the test set.

    Expects one row per (user, game). Returns (train_plays, test_plays).
    """
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(plays), dtype=bool)
    for _, positions in plays.groupby("user_id").indices.items():
        n_test = max(1, round(test_fraction * len(positions)))
        is_test[rng.choice(positions, size=n_test, replace=False)] = True
    return plays[~is_test].reset_index(drop=True), plays[is_test].reset_index(drop=True)


# ---------- Metrics ----------

def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Share of the top-k recommendations that are relevant."""
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Share of the relevant items found in the top-k."""
    return len(set(recommended[:k]) & relevant) / len(relevant)


def evaluate_model(
    model: Recommender, train_matrix: csr_matrix, test_matrix: csr_matrix, k: int = K
) -> dict[str, float]:
    """Fit on train, then average Precision@k / Recall@k over users with test items."""
    model.fit(train_matrix)
    precisions, recalls = [], []
    recommended_games: set[int] = set()
    for user_index in range(test_matrix.shape[0]):
        relevant = set(test_matrix[user_index].indices)
        if not relevant:
            continue
        recommended = model.recommend(user_index, k)
        assert not set(recommended) & set(train_matrix[user_index].indices), \
            "model recommended a game the user already played"
        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        recommended_games.update(recommended)
    return {
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
        "coverage": len(recommended_games) / train_matrix.shape[1],
        "n_users": len(precisions),
    }


def comparison_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One row per model, for the final results table."""
    return pd.DataFrame(results).T
