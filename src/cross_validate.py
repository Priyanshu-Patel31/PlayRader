"""Repeat the evaluation over several random splits and report mean +/- std.

One split on ~2.4k users is noisy; this shows which differences are real.

CAVEAT: hyperparameters (SVD k=5, KNN n=2000, binary scores) were tuned on a validation split
inside the seed-42 training data. Other seeds' test users overlap with that tuning data, so the
tuned models' numbers here are very slightly optimistic. Popularity has nothing tuned.

Usage:  python -m src.cross_validate
"""
import pandas as pd

from src.config import PROCESSED_DATA_DIR
from src.data import load_clean
from src.evaluate import evaluate_model, filter_active_users, per_user_holdout
from src.features import build_id_maps, build_user_game_matrix
from src.models.baseline import PopularityRecommender
from src.models.item_knn import ItemKNNRecommender
from src.models.mf import SVDRecommender

SEEDS = [42, 43, 44, 45, 46]
MODELS = {
    "popularity": lambda: PopularityRecommender(),
    "svd (binary, k=5)": lambda: SVDRecommender(5),
    "item-knn (binary, n=2000)": lambda: ItemKNNRecommender(2000),
}


def repeated_evaluation(seeds: list[int] = SEEDS) -> pd.DataFrame:
    """One row per (seed, model) with precision@10, recall@10, coverage."""
    plays = filter_active_users(load_clean())
    id_maps = build_id_maps(plays)
    rows = []
    for seed in seeds:
        train, test = per_user_holdout(plays, seed=seed)
        train_matrix = build_user_game_matrix(train.assign(played=1.0), id_maps, "played")
        test_matrix = build_user_game_matrix(test.assign(hit=1.0), id_maps, "hit")
        for name, make_model in MODELS.items():
            metrics = evaluate_model(make_model(), train_matrix, test_matrix)
            rows.append({"seed": seed, "model": name, **metrics})
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and std per model across seeds."""
    metrics = ["precision@10", "recall@10", "coverage"]
    summary = results.groupby("model")[metrics].agg(["mean", "std"])
    return summary.loc[list(MODELS)]


if __name__ == "__main__":
    results = repeated_evaluation()
    results.to_csv(PROCESSED_DATA_DIR / "cv_results.csv", index=False)
    print(summarise(results).round(4).to_string())

    pivot = results.pivot(index="seed", columns="model", values="precision@10")
    for loser in ["popularity", "svd (binary, k=5)"]:
        wins = int((pivot["item-knn (binary, n=2000)"] > pivot[loser]).sum())
        print(f"item-knn beats {loser} on precision in {wins}/{len(pivot)} splits")
