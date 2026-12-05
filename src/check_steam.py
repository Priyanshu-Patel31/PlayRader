"""Live smoke test of the Steam API path with your own account.

Usage:  python -m src.check_steam 76561198000000000 [game-name-fragment]
"""
import sys

from src.data import load_clean
from src.evaluate import filter_active_users
from src.features import build_id_maps, build_user_game_matrix
from src.models.baseline import PopularityRecommender
from src.models.item_knn import ItemKNNRecommender
from src.steam_api import (
    PrivateProfileError, SteamApiError, fetch_owned_games, load_api_key, recommend_for_library,
)


def main(steam_id: str, find: str | None = None) -> int:
    try:
        library = fetch_owned_games(steam_id, load_api_key())
    except PrivateProfileError as error:
        print(f"FAIL (private profile): {error}")
        return 1
    except SteamApiError as error:
        print(f"FAIL: {error}")
        return 1

    if find:
        rows = library[library["game"].str.contains(find, case=False, regex=False)]
        print(f"Library rows containing {find!r}:", rows.round(2).to_dict("records") or "NONE (not in library)")
    played = library[library["hours"] > 0]
    print(f"OK: fetched {len(library)} owned games, {len(played)} with playtime > 0.")
    print("Top 5 by hours:", played.nlargest(5, "hours")[["game", "hours"]].round(1).to_dict("records"))

    plays = filter_active_users(load_clean())
    id_maps = build_id_maps(plays)
    matrix = build_user_game_matrix(plays.assign(played=1.0), id_maps, "played")
    result = recommend_for_library(
        library, id_maps, ItemKNNRecommender(2000).fit(matrix), PopularityRecommender().fit(matrix))

    print(f"Matched {result.n_matched_games} of {result.n_library_games} played games "
          f"(popularity fallback: {result.used_popularity_fallback}).")
    print("Unknown (first 10):", result.unknown_games[:10])
    print("Recommendations:")
    for rank, game in enumerate(result.recommended_games, start=1):
        print(f"  {rank}. {game}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage: python -m src.check_steam <17-digit SteamID64> [game-name-fragment]")
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None))
