"""Tune SVD on a validation split carved out of TRAIN (the test set is never touched).

Usage:  python -m src.tune_svd
"""
import pandas as pd

from src.data import load_clean
from src.evaluate import evaluate_model, filter_active_users, per_user_holdout
from src.features import (
    GamePercentileScaler, build_id_maps, build_user_game_matrix, log_confidence,
)
from src.models.mf import SVDRecommender

N_COMPONENTS_GRID = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200]
SCORE_COLUMNS = ["binary", "log", "pct"]


def add_scores(train_plays: pd.DataFrame) -> pd.DataFrame:
    """Add binary / log / percentile scores, with the percentile scaler fit on these rows only."""
    scored = train_plays.assign(binary=1.0, log=log_confidence(train_plays["hours"]))
    scored["pct"] = GamePercentileScaler().fit(scored).transform(scored)
    return scored


def tune_svd() -> pd.DataFrame:
    """Return validation Precision@10 / Recall@10 for each (score, n_components)."""
    plays = filter_active_users(load_clean())
    train, _test = per_user_holdout(plays)                  # test is discarded here
    inner_train, validation = per_user_holdout(train)       # second split, inside train
    id_maps = build_id_maps(plays)

    inner_train = add_scores(inner_train)
    validation_matrix = build_user_game_matrix(validation.assign(hit=1.0), id_maps, "hit")

    rows = []
    for score_column in SCORE_COLUMNS:
        train_matrix = build_user_game_matrix(inner_train, id_maps, score_column)
        for n_components in N_COMPONENTS_GRID:
            metrics = evaluate_model(SVDRecommender(n_components), train_matrix, validation_matrix)
            rows.append({"score": score_column, "n_components": n_components, **metrics})
    return pd.DataFrame(rows)


def best_setting(results: pd.DataFrame) -> tuple[str, int]:
    """(score_column, n_components) with the highest validation Precision@10."""
    best = results.sort_values("precision@10", ascending=False).iloc[0]
    return best["score"], int(best["n_components"])


if __name__ == "__main__":
    results = tune_svd()
    print(results.round(4).pivot(index="n_components", columns="score", values="precision@10"))
    print("best (score, n_components):", best_setting(results))
