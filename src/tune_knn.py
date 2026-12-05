"""Tune item-KNN's n_neighbors on a validation split carved out of TRAIN (test is never touched).

Usage:  python -m src.tune_knn
"""
import pandas as pd

from src.data import load_clean
from src.evaluate import evaluate_model, filter_active_users, per_user_holdout
from src.features import build_id_maps, build_user_game_matrix
from src.models.item_knn import ItemKNNRecommender
from src.tune_svd import SCORE_COLUMNS, add_scores

N_NEIGHBORS_GRID = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]


def tune_knn() -> pd.DataFrame:
    """Return validation Precision@10 / Recall@10 for each (score, n_neighbors)."""
    plays = filter_active_users(load_clean())
    train, _test = per_user_holdout(plays)                  # test is discarded here
    inner_train, validation = per_user_holdout(train)       # second split, inside train
    id_maps = build_id_maps(plays)

    inner_train = add_scores(inner_train)
    validation_matrix = build_user_game_matrix(validation.assign(hit=1.0), id_maps, "hit")

    rows = []
    for score_column in SCORE_COLUMNS:
        train_matrix = build_user_game_matrix(inner_train, id_maps, score_column)
        for n_neighbors in N_NEIGHBORS_GRID:
            metrics = evaluate_model(ItemKNNRecommender(n_neighbors), train_matrix, validation_matrix)
            rows.append({"score": score_column, "n_neighbors": n_neighbors, **metrics})
    return pd.DataFrame(rows)


def best_setting(results: pd.DataFrame) -> tuple[str, int]:
    """(score_column, n_neighbors) with the highest validation Precision@10."""
    best = results.sort_values("precision@10", ascending=False).iloc[0]
    return best["score"], int(best["n_neighbors"])


if __name__ == "__main__":
    results = tune_knn()
    print(results.round(4).pivot(index="n_neighbors", columns="score", values="precision@10"))
    print("best (score, n_neighbors):", best_setting(results))
