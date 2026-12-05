"""Loading and cleaning steam-200k.csv."""
import re
from pathlib import Path

import pandas as pd

from src.config import RAW_COLUMNS, RAW_CSV_PATH


def load_raw(path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Read the headerless CSV and drop the useless `zero` column."""
    return pd.read_csv(path, header=None, names=RAW_COLUMNS).drop(columns="zero")


def keep_play_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep only 'play' rows (purchase rows have value=1.0, which is a flag, not hours).

    Returns columns: user_id, game, hours.
    """
    plays = raw[raw["behavior"] == "play"]
    plays = plays.rename(columns={"value": "hours"})
    return plays[["user_id", "game", "hours"]].reset_index(drop=True)


def merge_duplicates(plays: pd.DataFrame) -> pd.DataFrame:
    """Return exactly one row per (user_id, game).

    Exact copies are dropped first (summing them would double the hours),
    then rows with the same (user, game) but different hours are summed.
    """
    unique_rows = plays.drop_duplicates()
    merged = unique_rows.groupby(["user_id", "game"], as_index=False)["hours"].sum()
    return merged


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline: play rows only, one row per (user, game), hours > 0."""
    plays = merge_duplicates(keep_play_rows(raw))
    return plays[plays["hours"] > 0].reset_index(drop=True)


def load_clean(path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Convenience: load_raw + clean."""
    return clean(load_raw(path))


def normalise_name(name: str) -> str:
    """Lowercase and strip everything except letters/digits."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


_EDITION_WORDS = (
    "game of the year|goty|definitive|complete|enhanced|deluxe|digital deluxe|ultimate|gold|"
    "special|anniversary|standard|hd"
)
# Only TRAILING edition words, so real titles like "Special Forces" are untouched.
_TRAILING_EDITION = re.compile(
    rf"(?:\s+(?:the\s+)?(?:{_EDITION_WORDS})\s+edition|\s+remastered|\s+remaster|\s+legacy|\s+beta|\s+goty)+$"
)


def edition_stripped_key(name: str) -> str:
    """Like normalise_name, but first drops trailing edition words.

    'Grand Theft Auto V Legacy' and 'Grand Theft Auto V' -> same key.
    Used only as a fallback after an exact normalised match fails.
    """
    words = " ".join(re.findall(r"[a-z0-9]+", name.lower()))
    return _TRAILING_EDITION.sub("", words).replace(" ", "")


def find_near_duplicate_names(games: pd.Series) -> dict[str, list[str]]:
    """Group game names that are identical after normalisation.

    Report only: the caller decides whether to merge. Returns
    {normalised_key: [original names...]} for keys with 2+ distinct names.
    """
    groups: dict[str, list[str]] = {}
    for name in games.unique():
        groups.setdefault(normalise_name(name), []).append(name)
    return {key: names for key, names in groups.items() if len(names) > 1}
