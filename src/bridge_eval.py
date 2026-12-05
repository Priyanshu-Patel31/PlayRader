"""Simulated test of the tag bridge: does it help when a user's games are unknown to the model?

For each test user, hide some of their TRAINING games that have tags (as if they were modern
games missing from the dataset) and compare, on the user's held-out test games:
    A  visible games only                      (no bridge)
    B  visible + tag-bridged neighbours        (the idea under test)
    R  visible + RANDOM tagged games, same weights as B   (control: is it the similarity?)
    C  full training profile                   (oracle upper bound)

Settings are fixed up front (not tuned): 3 neighbours, min similarity 0.5, hide 50%.

Usage:  python -m src.bridge_eval [hide_fraction]      (default 0.5 = the pre-registered setting)
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.bridge import NEIGHBORS_PER_GAME, TagIndex, load_cached_dataset_tags
from src.data import load_clean
from src.evaluate import (
    filter_active_users, per_user_holdout, precision_at_k, recall_at_k,
)
from src.features import IdMaps, build_id_maps, build_user_game_matrix
from src.models.item_knn import ItemKNNRecommender

HIDE_FRACTION = 0.5
SEEDS = [42, 43, 44, 45, 46]
K = 10
N_BOOTSTRAP = 2000


def bridge_weights(
    hidden_games: list[str], index: TagIndex, tags_by_game: dict[str, dict[str, int]],
    forbidden: set[str],
) -> dict[str, float]:
    """Neighbour weights for hidden games: nearest tagged games, never a hidden game or itself."""
    weights: dict[str, float] = {}
    for game in hidden_games:
        neighbours = index.nearest(tags_by_game[game], k=NEIGHBORS_PER_GAME + len(forbidden) + 1)
        kept = [(g, s) for g, s in neighbours if g not in forbidden][:NEIGHBORS_PER_GAME]
        for neighbour, similarity in kept:
            weights[neighbour] = max(weights.get(neighbour, 0.0), similarity)
    return weights


def _vector(weights: dict[int, float], n_games: int) -> csr_matrix:
    columns = sorted(weights)
    return csr_matrix(([weights[c] for c in columns], ([0] * len(columns), columns)),
                      shape=(1, n_games))


def simulate(seed: int, hide_fraction: float = HIDE_FRACTION) -> pd.DataFrame:
    """One row per evaluated user with precision/recall for arms A, B, R, C."""
    plays = filter_active_users(load_clean())
    train, test = per_user_holdout(plays)                      # the standard seed-42 split
    id_maps: IdMaps = build_id_maps(plays)
    n_games = len(id_maps.games)
    train_matrix = build_user_game_matrix(train.assign(p=1.0), id_maps, "p")
    test_matrix = build_user_game_matrix(test.assign(hit=1.0), id_maps, "hit")

    tags_by_game = {g: t for g, t in load_cached_dataset_tags().items() if g in id_maps.game_to_index}
    index = TagIndex(tags_by_game)
    tagged_games = sorted(tags_by_game)
    model = ItemKNNRecommender(2000).fit(train_matrix)
    rng = np.random.default_rng(seed)

    rows = []
    for user in range(train_matrix.shape[0]):
        relevant = set(test_matrix[user].indices)
        train_columns = [int(c) for c in train_matrix[user].indices]
        tagged_train = [id_maps.games[c] for c in train_columns if id_maps.games[c] in tags_by_game]
        if not relevant or len(tagged_train) < 2:
            continue
        n_hide = max(1, round(hide_fraction * len(tagged_train)))
        hidden = [str(g) for g in rng.choice(tagged_train, size=n_hide, replace=False)]
        visible = {c: 1.0 for c in train_columns if id_maps.games[c] not in set(hidden)}
        if not visible:
            continue

        bridged = bridge_weights(hidden, index, tags_by_game, forbidden=set(hidden))
        weights_b = dict(visible)
        for game, similarity in bridged.items():
            column = id_maps.game_to_index[game]
            weights_b[column] = max(weights_b.get(column, 0.0), similarity)

        # Control: same number of neighbours and same similarity weights, but random tagged games.
        candidates = [g for g in tagged_games if g not in set(hidden)]
        random_games = rng.choice(candidates, size=min(len(bridged), len(candidates)), replace=False)
        weights_r = dict(visible)
        for game, similarity in zip(random_games, bridged.values()):
            column = id_maps.game_to_index[str(game)]
            weights_r[column] = max(weights_r.get(column, 0.0), similarity)

        arms = {"A": visible, "B": weights_b, "R": weights_r, "C": {c: 1.0 for c in train_columns}}
        row = {"user": user, "n_hidden": len(hidden), "n_bridged": len(bridged)}
        for arm, weights in arms.items():
            recommended = model.recommend_for_vector(_vector(weights, n_games), K, exclude=train_columns)
            row[f"p_{arm}"] = precision_at_k(recommended, relevant, K)
            row[f"r_{arm}"] = recall_at_k(recommended, relevant, K)
        rows.append(row)
    return pd.DataFrame(rows).assign(seed=seed)


def paired_bootstrap(differences: np.ndarray, seed: int = 42) -> tuple[float, float, float]:
    """Mean difference and 95% bootstrap interval, resampling users."""
    rng = np.random.default_rng(seed)
    means = [rng.choice(differences, size=len(differences), replace=True).mean()
             for _ in range(N_BOOTSTRAP)]
    return float(differences.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def report(results: pd.DataFrame) -> None:
    n_users = results.groupby("seed").size().iloc[0]
    print(f"Users evaluated per seed: ~{n_users} | avg hidden games: {results['n_hidden'].mean():.1f} "
          f"| avg bridged neighbours: {results['n_bridged'].mean():.1f}\n")
    labels = {"A": "A  no bridge", "B": "B  tag bridge", "R": "R  random control", "C": "C  oracle (nothing hidden)"}
    per_seed = results.groupby("seed")[[f"{m}_{a}" for a in labels for m in "pr"]].mean()
    table = pd.DataFrame({
        label: {"precision@10": f"{per_seed[f'p_{arm}'].mean():.4f} +/- {per_seed[f'p_{arm}'].std():.4f}",
                "recall@10": f"{per_seed[f'r_{arm}'].mean():.4f} +/- {per_seed[f'r_{arm}'].std():.4f}"}
        for arm, label in labels.items()}).T
    print(table.to_string(), "\n")
    for metric in ("p", "r"):
        for name, a, b in [("bridge vs no bridge (B - A)", "A", "B"),
                           ("bridge vs random control (B - R)", "R", "B")]:
            difference = results[f"{metric}_{b}"] - results[f"{metric}_{a}"]
            per_user = difference.groupby(results["user"]).mean()    # same user repeats across seeds
            mean, low, high = paired_bootstrap(per_user.to_numpy())
            verdict = "significant" if low > 0 or high < 0 else "NOT significant"
            print(f"{'precision' if metric == 'p' else 'recall'}@10, {name}: "
                  f"{mean:+.4f}  95% CI [{low:+.4f}, {high:+.4f}]  -> {verdict}")


if __name__ == "__main__":
    import sys
    fraction = float(sys.argv[1]) if len(sys.argv) > 1 else HIDE_FRACTION
    print(f"Hide fraction: {fraction}" + ("" if fraction == HIDE_FRACTION else "  (EXPLORATORY: not the pre-registered 0.5)"))
    report(pd.concat([simulate(seed, fraction) for seed in SEEDS], ignore_index=True))
