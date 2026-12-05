"""Phase 8: game metadata. Dataset name -> appid (Steam store search) -> user tags (SteamSpy).

Why not a catalogue download? Steam's GetAppList is gone (404) and SteamSpy's 'all' list holds
only ~2.3k apps and misses even Team Fortress 2 and Dota 2. So we search per game and accept a
result only if its normalised name equals ours.

Everything fetched is cached on disk (data/processed/, gitignored), so runs can be interrupted
and resumed, and tests never need the network.

Usage:
    python -m src.metadata pilot 200    # seeded random sample: map names, fetch tags, report coverage
    python -m src.metadata top 300      # the 300 most-played games: map names, fetch tags, report coverage
"""
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from src.config import PROCESSED_DATA_DIR, RANDOM_STATE
from src.data import edition_stripped_key, load_clean, normalise_name
from src.evaluate import filter_active_users

STORE_SEARCH_URL = "https://store.steampowered.com/api/storesearch/"
STEAMSPY_URL = "https://steamspy.com/api.php"
SEARCH_CACHE_DIR = PROCESSED_DATA_DIR / "store_search"
TAGS_CACHE_DIR = PROCESSED_DATA_DIR / "steamspy_tags"
USER_AGENT = "steam-recommender-portfolio/0.1"      # generic: no personal details
REQUEST_DELAY_SECONDS = 1.2                         # polite: under ~1 request per second
REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 4
MIN_TAGS = 3                                        # fewer tags than this = not usable


class MetadataError(Exception):
    """Fetching or parsing metadata failed."""


# ---------- HTTP (polite, with backoff) ----------

def _get_json(url: str, params: dict) -> dict:
    """GET JSON, backing off on 429/5xx and network errors."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS,
                                    headers={"User-Agent": USER_AGENT})
        except requests.RequestException:
            response = None
        if response is not None and response.status_code == 200:
            return response.json()
        if response is not None and response.status_code not in (429, 500, 502, 503, 504):
            raise MetadataError(f"HTTP {response.status_code} from {url}")
        time.sleep(15 * attempt)                     # back off, then retry
    raise MetadataError(f"No successful response from {url} after {MAX_RETRIES} tries.")


def _read_cache(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_cache(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


# ---------- Dataset name -> appid ----------

def pick_appid(game: str, results: list[dict]) -> tuple[str, int | None]:
    """Choose an appid from store-search results: ('ok', id) | ('ambiguous', None) | ('unmatched', None).

    Only apps whose normalised name equals ours count (then edition-stripped as a fallback).
    Several different matches are refused rather than guessed.
    """
    apps = [r for r in results if r.get("type", "app") == "app"]
    for same_name in (lambda r: normalise_name(r["name"]) == normalise_name(game),
                      lambda r: edition_stripped_key(r["name"]) == edition_stripped_key(game)):
        found = {r["id"] for r in apps if same_name(r)}
        if len(found) == 1:
            return "ok", next(iter(found))
        if len(found) > 1:
            return "ambiguous", None
    return "unmatched", None


def search_store(game: str, cache_dir: Path = SEARCH_CACHE_DIR) -> list[dict]:
    """Store-search results [{id, name, type}] for a game name. Cached."""
    path = cache_dir / f"{normalise_name(game)[:100]}.json"
    cached = _read_cache(path)
    if cached is not None:
        return cached
    raw = _get_json(STORE_SEARCH_URL, {"term": game, "cc": "us", "l": "english"})
    results = [{"id": int(i["id"]), "name": i.get("name", ""), "type": i.get("type", "app")}
               for i in raw.get("items", [])]
    _write_cache(path, results)
    time.sleep(REQUEST_DELAY_SECONDS)
    return results


def map_games_to_appids(
    games: list[str], search: Callable[[str], list[dict]] = search_store
) -> tuple[dict[str, int], list[str], list[str]]:
    """Map dataset game names to appids. Returns (mapping, unmatched, ambiguous)."""
    mapping: dict[str, int] = {}
    unmatched: list[str] = []
    ambiguous: list[str] = []
    for game in games:
        status, appid = pick_appid(game, search(game))
        if status == "ok":
            mapping[game] = appid
        elif status == "ambiguous":
            ambiguous.append(game)
        else:
            unmatched.append(game)
    return mapping, unmatched, ambiguous


def read_cached_search(game: str, cache_dir: Path = SEARCH_CACHE_DIR) -> list[dict] | None:
    """Cached store-search results, or None if never fetched (never touches the network)."""
    return _read_cache(cache_dir / f"{normalise_name(game)[:100]}.json")


def read_cached_tags(appid: int, cache_dir: Path = TAGS_CACHE_DIR) -> dict[str, int] | None:
    """Cached tags, or None if never fetched (never touches the network)."""
    return _read_cache(cache_dir / f"{appid}.json")


# ---------- Tags per app ----------

def fetch_app_tags(appid: int, cache_dir: Path = TAGS_CACHE_DIR) -> dict[str, int]:
    """User-voted tags {tag: votes} from SteamSpy. Cached; empty dict if the app has none."""
    path = cache_dir / f"{appid}.json"
    cached = _read_cache(path)
    if cached is not None:
        return cached
    raw = _get_json(STEAMSPY_URL, {"request": "appdetails", "appid": appid})
    tags = raw.get("tags") or {}
    tags = tags if isinstance(tags, dict) else {}    # SteamSpy sends [] when there are none
    _write_cache(path, tags)
    time.sleep(REQUEST_DELAY_SECONDS)
    return tags


# ---------- Coverage ----------

def players_per_game() -> pd.Series:
    """Players per game for the model's own universe (users with >= 5 games)."""
    plays = filter_active_users(load_clean())
    return plays.groupby("game")["user_id"].nunique()


def coverage_summary(player_counts: pd.Series, covered: set[str]) -> dict[str, float]:
    """Share of games AND share of player-game interactions that are covered."""
    is_covered = player_counts.index.isin(covered)
    return {
        "games": len(player_counts),
        "covered_games": int(is_covered.sum()),
        "share_of_games": float(is_covered.mean()),
        "share_of_interactions": float(player_counts[is_covered].sum() / player_counts.sum()),
    }


# ---------- Command line ----------

def _cmd_pilot(sample_size: int) -> None:
    counts = players_per_game()
    rng = np.random.default_rng(RANDOM_STATE)
    sample = sorted(rng.choice(counts.index.to_numpy(), size=min(sample_size, len(counts)), replace=False))
    sample_counts = counts[sample]

    mapping, unmatched, ambiguous = {}, [], []
    tagged: set[str] = set()
    for i, game in enumerate(sample, start=1):
        found, miss, amb = map_games_to_appids([game])
        mapping.update(found), unmatched.extend(miss), ambiguous.extend(amb)
        if game in found and len(fetch_app_tags(found[game])) >= MIN_TAGS:
            tagged.add(game)
        if i % 25 == 0:
            print(f"  {i}/{len(sample)} done", flush=True)

    print(f"\nSample of {len(sample)} games (seed {RANDOM_STATE}):")
    print(f"  mapped to an appid: {len(mapping)} | unmatched: {len(unmatched)} | ambiguous: {len(ambiguous)}")
    for label, covered in [("mapped", set(mapping)), (f"usable tags (>= {MIN_TAGS})", tagged)]:
        s = coverage_summary(sample_counts, covered)
        print(f"  {label}: {s['share_of_games']:.1%} of games, {s['share_of_interactions']:.1%} of plays")
    print("  most-played unmatched:", sample_counts[unmatched].nlargest(5).to_dict())
    print("  most-played mapped-but-untagged:",
          sample_counts[sorted(set(mapping) - tagged)].nlargest(5).to_dict())


def _cmd_top(n_games: int) -> None:
    """Same as pilot, but for the most-played games (biggest share of interactions)."""
    counts = players_per_game().nlargest(n_games)
    mapping, unmatched, ambiguous = {}, [], []
    tagged: set[str] = set()
    for i, game in enumerate(counts.index, start=1):
        found, miss, amb = map_games_to_appids([game])
        mapping.update(found), unmatched.extend(miss), ambiguous.extend(amb)
        if game in found and len(fetch_app_tags(found[game])) >= MIN_TAGS:
            tagged.add(game)
        if i % 25 == 0:
            print(f"  {i}/{len(counts)} done", flush=True)
    all_plays = players_per_game().sum()
    print(f"\nTop {len(counts)} games = {counts.sum() / all_plays:.1%} of all plays.")
    print(f"  mapped: {len(mapping)} | unmatched: {len(unmatched)} | ambiguous: {len(ambiguous)}")
    s = coverage_summary(counts, tagged)
    print(f"  usable tags: {s['share_of_games']:.1%} of these games, {s['share_of_interactions']:.1%} of their plays")
    print("  most-played unmatched:", counts[unmatched].nlargest(8).to_dict())


if __name__ == "__main__":
    commands = {"pilot": _cmd_pilot, "top": _cmd_top}
    if len(sys.argv) != 3 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](int(sys.argv[2]))
