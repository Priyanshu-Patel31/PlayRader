"""Confidence scores, ID mappings, and the sparse user x game matrix."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


# ---------- ID mappings (single source of truth) ----------

@dataclass(frozen=True)
class IdMaps:
    """user_id <-> row index and game name <-> column index (like two HashMaps each way)."""
    user_ids: list[int]          # row index -> user_id
    games: list[str]             # column index -> game name
    user_to_index: dict[int, int]
    game_to_index: dict[str, int]


def build_id_maps(plays: pd.DataFrame) -> IdMaps:
    """Create stable (sorted) mappings from a cleaned plays table."""
    user_ids = sorted(plays["user_id"].unique().tolist())
    games = sorted(plays["game"].unique().tolist())
    return IdMaps(
        user_ids=user_ids,
        games=games,
        user_to_index={u: i for i, u in enumerate(user_ids)},
        game_to_index={g: i for i, g in enumerate(games)},
    )


# ---------- Confidence v1: log of hours ----------

def log_confidence(hours: pd.Series) -> pd.Series:
    """v1 confidence = log(1 + hours). Tames the long tail."""
    return np.log1p(hours)


# ---------- Confidence v2: per-game percentile ----------

class GamePercentileScaler:
    """Score = a user's playtime as a percentile among players of the same game.

    Call fit() on TRAINING data only, then transform() on any data. Fitting on
    the test set would leak information (CLAUDE.md: no data leakage).
    """

    UNKNOWN_GAME_SCORE = 0.5  # neutral score for games never seen in fit()

    def __init__(self) -> None:
        self._sorted_hours: dict[str, np.ndarray] = {}

    def fit(self, plays: pd.DataFrame) -> "GamePercentileScaler":
        """Store each game's sorted hours."""
        self._sorted_hours = {
            game: np.sort(group["hours"].to_numpy())
            for game, group in plays.groupby("game")
        }
        return self

    def transform(self, plays: pd.DataFrame) -> pd.Series:
        """Midrank percentile in (0, 1): (hours below + 0.5 * hours equal) / n."""
        scores = np.full(len(plays), self.UNKNOWN_GAME_SCORE)
        for game, positions in plays.groupby("game").indices.items():
            reference = self._sorted_hours.get(game)
            if reference is None:
                continue
            hours = plays["hours"].to_numpy()[positions]
            below = np.searchsorted(reference, hours, side="left")
            at_or_below = np.searchsorted(reference, hours, side="right")
            scores[positions] = (below + at_or_below) / (2 * len(reference))
        return pd.Series(scores, index=plays.index)


# ---------- Sparse matrix ----------

def build_user_game_matrix(
    plays: pd.DataFrame, id_maps: IdMaps, value_column: str
) -> csr_matrix:
    """Build a (n_users x n_games) CSR matrix from `plays[value_column]`.

    Rows whose user or game is missing from id_maps are skipped.
    """
    rows = plays["user_id"].map(id_maps.user_to_index)
    cols = plays["game"].map(id_maps.game_to_index)
    known = rows.notna() & cols.notna()
    return csr_matrix(
        (plays.loc[known, value_column].to_numpy(),
         (rows[known].astype(int).to_numpy(), cols[known].astype(int).to_numpy())),
        shape=(len(id_maps.user_ids), len(id_maps.games)),
    )
