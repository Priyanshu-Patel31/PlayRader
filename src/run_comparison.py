"""Run every model on the same split and print/save one comparison table.

Usage:  python -m src.run_comparison
"""
from src.config import PROCESSED_DATA_DIR
from src.data import load_clean
from src.evaluate import (
    comparison_table, evaluate_model, filter_active_users, per_user_holdout,
)
from src.features import (
    GamePercentileScaler, build_id_maps, build_user_game_matrix, log_confidence,
)
from src.models.baseline import PopularityRecommender
from src.models.item_knn import ItemKNNRecommender
from src.models.mf import SVDRecommender
from src.tune_knn import best_setting as best_knn_setting, tune_knn
from src.tune_svd import best_setting, tune_svd


def main() -> None:
    plays = filter_active_users(load_clean())
    train, test = per_user_holdout(plays)
    id_maps = build_id_maps(plays)

    # All scores are derived from TRAIN only (the percentile scaler is fit on train).
    train = train.assign(binary=1.0, log=log_confidence(train["hours"]))
    train["pct"] = GamePercentileScaler().fit(train).transform(train)
    test_matrix = build_user_game_matrix(test.assign(hit=1.0), id_maps, "hit")

    results = {"popularity": evaluate_model(
        PopularityRecommender(), build_user_game_matrix(train, id_maps, "binary"), test_matrix)}
    models = {"item-knn": ItemKNNRecommender, "svd": SVDRecommender}
    for model_name, model_class in models.items():
        for score_column in ["binary", "log", "pct"]:
            train_matrix = build_user_game_matrix(train, id_maps, score_column)
            results[f"{model_name} ({score_column})"] = evaluate_model(
                model_class(), train_matrix, test_matrix)

    # SVD with settings chosen on a validation split inside train (see src/tune_svd.py).
    best_score, best_components = best_setting(tune_svd())
    results[f"svd TUNED ({best_score}, k={best_components})"] = evaluate_model(
        SVDRecommender(best_components),
        build_user_game_matrix(train, id_maps, best_score), test_matrix)

    # Item-KNN with n_neighbors chosen on a validation split inside train (see src/tune_knn.py).
    knn_score, knn_neighbors = best_knn_setting(tune_knn())
    results[f"item-knn TUNED ({knn_score}, n={knn_neighbors})"] = evaluate_model(
        ItemKNNRecommender(knn_neighbors),
        build_user_game_matrix(train, id_maps, knn_score), test_matrix)

    table = comparison_table(results).round(4)
    print(table)
    table.to_csv(PROCESSED_DATA_DIR / "results.csv")


if __name__ == "__main__":
    main()
