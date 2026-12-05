"""Project-wide constants: paths, random seed, and recommendation list size."""
from pathlib import Path

# Project root = parent of the src/ folder this file lives in.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_CSV_PATH = RAW_DATA_DIR / "steam-200k.csv"

# Column names for steam-200k.csv (the file has no header row).
RAW_COLUMNS = ["user_id", "game", "behavior", "value", "zero"]

# Fixed seed: every random operation must use this so results are reproducible.
RANDOM_STATE = 42

# Number of recommendations per user (Precision@K / Recall@K).
K = 10
