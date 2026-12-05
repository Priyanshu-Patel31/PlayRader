"""Pilot: bridge games that are missing from the dataset to similar dataset games via tags.

Idea: a modern game you played (say Hollow Knight) is not in the 2016 dataset, so item-KNN
ignores it. If its SteamSpy tags are close to some dataset games' tags, we add those dataset
games to your vector at a weight equal to the tag similarity, so item-KNN can use them.

Usage:  python -m src.bridge <your 17-digit SteamID64>
"""
import sys
from typing import Callable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from src.features import IdMaps
from src.metadata import (
    MIN_TAGS, fetch_app_tags, pick_appid, players_per_game, read_cached_search, read_cached_tags,
)
from src.steam_api import match_library_to_dataset

MAX_TAGS_PER_GAME = 20      # keep the strongest tags only; the long tail is noise
NEIGHBORS_PER_GAME = 3      # dataset games each unknown game is bridged to
MIN_SIMILARITY = 0.5        # below this, a "neighbour" is not similar enough to trust


class TagIndex:
    """Cosine similarity between a tag set and the tagged dataset games."""

    def __init__(self, tags_by_game: dict[str, dict[str, int]]) -> None:
        self.games = sorted(tags_by_game)
        self.vocabulary = {tag: i for i, tag in enumerate(
            sorted({tag for tags in tags_by_game.values() for tag in tags}))}
        self.matrix = normalize(csr_matrix(np.vstack(
            [self._dense(tags_by_game[game]) for game in self.games])))

    def _dense(self, tags: dict[str, int]) -> np.ndarray:
        """Tag votes -> vector: top tags only, each scaled by the game's strongest tag."""
        vector = np.zeros(len(self.vocabulary))
        top = sorted(tags.items(), key=lambda item: -item[1])[:MAX_TAGS_PER_GAME]
        strongest = top[0][1] if top else 0
        for tag, votes in top:
            if tag in self.vocabulary and strongest > 0:
                vector[self.vocabulary[tag]] = votes / strongest
        return vector

    def nearest(self, tags: dict[str, int], k: int = NEIGHBORS_PER_GAME,
                min_similarity: float = MIN_SIMILARITY) -> list[tuple[str, float]]:
        """Up to k most similar dataset games with similarity >= min_similarity."""
        query = self._dense(tags)
        if not query.any():
            return []
        similarity = (self.matrix @ (query / np.linalg.norm(query))).ravel()
        best = np.argsort(-similarity)[:k]
        return [(self.games[i], float(similarity[i])) for i in best if similarity[i] >= min_similarity]


def load_cached_dataset_tags() -> dict[str, dict[str, int]]:
    """Tags for every dataset game already mapped and fetched (cache only, no network)."""
    tags_by_game = {}
    for game in players_per_game().index:
        results = read_cached_search(game)
        status, appid = pick_appid(game, results) if results else ("unmatched", None)
        tags = read_cached_tags(appid) if status == "ok" else None
        if tags and len(tags) >= MIN_TAGS:
            tags_by_game[game] = tags
    return tags_by_game


def bridged_vector(
    library: pd.DataFrame, id_maps: IdMaps, index: TagIndex,
    get_tags: Callable[[int], dict[str, int]] = fetch_app_tags,
) -> tuple[csr_matrix, list[int], dict[str, list[tuple[str, float]]]]:
    """Library -> (vector with bridged games added, indices to exclude, unknown game -> neighbours).

    Games you actually played (matched) get weight 1.0 and are excluded from recommendations.
    Bridged neighbours get weight = tag similarity and stay recommendable.
    """
    n_games = len(id_maps.games)
    base, _, unknown_names, _ = match_library_to_dataset(library, id_maps, n_games)
    weights = {int(i): 1.0 for i in base.indices}
    played_indices = sorted(weights)

    unknown_rows = library[library["game"].isin(unknown_names) & (library["hours"] > 0)]
    bridges: dict[str, list[tuple[str, float]]] = {}
    for appid, name in zip(unknown_rows["appid"], unknown_rows["game"]):
        if pd.isna(appid):
            continue
        neighbours = index.nearest(get_tags(int(appid)))
        bridges[name] = neighbours
        for neighbour, similarity in neighbours:
            column = id_maps.game_to_index.get(neighbour)
            if column is not None:
                weights[column] = max(weights.get(column, 0.0), similarity)

    columns = sorted(weights)
    vector = csr_matrix(([weights[c] for c in columns], ([0] * len(columns), columns)),
                        shape=(1, n_games))
    return vector, played_indices, bridges


def _main(steam_id: str) -> int:
    from src.data import load_clean
    from src.evaluate import filter_active_users
    from src.features import build_id_maps, build_user_game_matrix
    from src.models.item_knn import ItemKNNRecommender
    from src.steam_api import SteamApiError, fetch_owned_games, load_api_key

    try:
        library = fetch_owned_games(steam_id, load_api_key())
    except SteamApiError as error:
        print(f"FAIL: {error}")
        return 1

    plays = filter_active_users(load_clean())
    id_maps = build_id_maps(plays)
    matrix = build_user_game_matrix(plays.assign(played=1.0), id_maps, "played")
    model = ItemKNNRecommender(2000).fit(matrix)
    index = TagIndex(load_cached_dataset_tags())
    print(f"Tag index covers {len(index.games)} dataset games.")

    base, played_indices, _, _ = match_library_to_dataset(library, id_maps, len(id_maps.games))
    before = model.recommend_for_vector(base, 10)
    vector, played_indices, bridges = bridged_vector(library, id_maps, index)
    after = model.recommend_for_vector(vector, 10, exclude=played_indices)

    print(f"\nPlayed games matched directly: {len(played_indices)}")
    bridged = {name: n for name, n in bridges.items() if n}
    print(f"Unknown played games: {len(bridges)} | bridged to >=1 dataset game: {len(bridged)}")
    for name, neighbours in list(bridged.items())[:15]:
        print(f"  {name}  ->  " + ", ".join(f"{g} ({s:.2f})" for g, s in neighbours))
    print("\nBEFORE (matched games only):", [id_maps.games[i] for i in before])
    print("AFTER  (with bridging):     ", [id_maps.games[i] for i in after])
    print("Changed:", len(set(after) - set(before)), "of 10")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.bridge <17-digit SteamID64>")
    sys.exit(_main(sys.argv[1]))
