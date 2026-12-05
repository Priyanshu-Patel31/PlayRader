"""Fetch a user's Steam library and turn it into recommendations (with cold-start handling)."""
import os
import re
from dataclasses import dataclass, field

import pandas as pd
import requests
from dotenv import load_dotenv
from scipy.sparse import csr_matrix

from src.config import K, PROJECT_ROOT
from src.data import edition_stripped_key, normalise_name
from src.features import IdMaps

OWNED_GAMES_URL = "https://api.steampowered.com/IPlayerService/GetOwnedGames/v0001/"
REQUEST_TIMEOUT_SECONDS = 10
STEAM_ID_PATTERN = re.compile(r"^\d{17}$")
PLACEHOLDER_KEY = "your_steam_api_key_here"


class SteamApiError(Exception):
    """Anything that goes wrong talking to Steam. Messages never contain the API key."""


class PrivateProfileError(SteamApiError):
    """The profile's game details are not public."""


@dataclass
class RecommendationResult:
    """What the app needs to show: games, plus how trustworthy they are."""
    recommended_games: list[str]
    n_library_games: int            # games with playtime > 0
    n_matched_games: int            # of those, how many exist in our dataset
    unknown_games: list[str] = field(default_factory=list)
    used_popularity_fallback: bool = False
    reasons: dict[str, list[str]] = field(default_factory=dict)  # game -> your games behind it


# ---------- Talking to Steam ----------

def load_api_key() -> str:
    """Read STEAM_API_KEY from .env / environment. Fails with a clear message if missing."""
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("STEAM_API_KEY", "").strip()
    if not key or key == PLACEHOLDER_KEY:
        raise SteamApiError("STEAM_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def validate_steam_id(steam_id: str) -> str:
    """SteamID64 is exactly 17 digits (vanity URLs are not supported yet)."""
    steam_id = steam_id.strip()
    if not STEAM_ID_PATTERN.match(steam_id):
        raise SteamApiError("Steam ID must be the 17-digit SteamID64, e.g. 76561198000000000.")
    return steam_id


def fetch_owned_games(steam_id: str, api_key: str) -> pd.DataFrame:
    """Return the user's library as columns [game, hours] (all owned games, hours may be 0)."""
    params = {"key": api_key, "steamid": validate_steam_id(steam_id),
              "include_appinfo": 1, "include_played_free_games": 1, "format": "json"}
    try:
        response = requests.get(OWNED_GAMES_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.RequestException as error:
        # `from None` + no str(error): requests puts the full URL (with the key) in its messages.
        raise SteamApiError(f"Could not reach Steam ({type(error).__name__}).") from None

    if response.status_code in (401, 403):
        raise SteamApiError("Steam rejected the API key (or access is forbidden).")
    if response.status_code != 200:
        raise SteamApiError(f"Steam returned HTTP {response.status_code}.")

    body = response.json().get("response", {})
    if not body:
        raise PrivateProfileError("No game data returned: the profile's game details look private.")
    games = body.get("games", [])
    return pd.DataFrame({
        "appid": [g.get("appid") for g in games],     # kept for exact matching in later phases
        "game": [g.get("name", "") for g in games],
        "hours": [g.get("playtime_forever", 0) / 60 for g in games],   # API gives minutes
    })


# ---------- Mapping to our dataset ----------

def match_library_to_dataset(
    library: pd.DataFrame, id_maps: IdMaps, n_games: int
) -> tuple[csr_matrix, int, list[str], int]:
    """Turn a library into a (1 x n_games) binary vector over OUR games.

    Only games with playtime > 0 count as played (same as the training data).
    Returns (vector, n_played, unknown_game_names, n_matched).
    """
    name_to_index: dict[str, int] = {}
    stripped_candidates: dict[str, set[int]] = {}
    for name, index in id_maps.game_to_index.items():
        name_to_index.setdefault(normalise_name(name), index)   # first wins on collisions
        stripped_candidates.setdefault(edition_stripped_key(name), set()).add(index)
    # Edition-stripped fallback keys, only when they point to exactly one game (no guessing).
    stripped_to_index = {key: next(iter(found)) for key, found in stripped_candidates.items()
                         if len(found) == 1}

    played = library[library["hours"] > 0]
    matched_indices: set[int] = set()
    unknown: list[str] = []
    for name in played["game"]:
        stripped = edition_stripped_key(name)
        index = name_to_index.get(normalise_name(name))          # 1) exact (normalised)
        if index is None:
            index = name_to_index.get(stripped)                  # 2) Steam name minus edition words
        if index is None:
            index = stripped_to_index.get(stripped)              # 3) dataset name minus edition words
        if index is None:
            unknown.append(name)
        else:
            matched_indices.add(index)

    columns = sorted(matched_indices)
    vector = csr_matrix(([1.0] * len(columns), ([0] * len(columns), columns)), shape=(1, n_games))
    return vector, len(played), unknown, len(columns)


# ---------- Recommending ----------

def recommend_for_library(
    library: pd.DataFrame, id_maps: IdMaps, model, fallback_model, k: int = K
) -> RecommendationResult:
    """Personalised recommendations, or the popularity fallback if nothing matches (cold start).

    `model` and `fallback_model` must already be fitted and offer recommend_for_vector().
    """
    n_games = len(id_maps.games)
    vector, n_played, unknown, n_matched = match_library_to_dataset(library, id_maps, n_games)
    cold_start = n_matched == 0
    chosen = fallback_model if cold_start else model
    indices = chosen.recommend_for_vector(vector, k)
    reasons = {}
    if not cold_start and hasattr(chosen, "explain"):
        reasons = {id_maps.games[i]: [id_maps.games[j] for j in chosen.explain(vector, i)]
                   for i in indices}
    return RecommendationResult(
        recommended_games=[id_maps.games[i] for i in indices],
        reasons=reasons,
        n_library_games=n_played,
        n_matched_games=n_matched,
        unknown_games=unknown,
        used_popularity_fallback=cold_start,
    )


def recommend_for_steam_id(steam_id: str, id_maps: IdMaps, model, fallback_model, k: int = K) -> RecommendationResult:
    """End to end: Steam ID -> library -> recommendations."""
    library = fetch_owned_games(steam_id, load_api_key())
    return recommend_for_library(library, id_maps, model, fallback_model, k)
