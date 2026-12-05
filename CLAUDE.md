# CLAUDE.md — Steam Game Recommender

## What this project is
A game recommender for Steam players, built with **collaborative filtering on playtime**.
It takes the games a user has played and for how many hours, and recommends games they haven't played.
It's an ML internship portfolio project, so clean code and clear explanations matter as much as accuracy.

## Who you're working with
- A college student who knows Java well and is newer to Python and ML.
- The goal is **to learn and understand**, not just to get working code.
- Draw comparisons to Java when they help (e.g. venv ≈ a separate Maven project, a dict ≈ HashMap).

## How to work (important)
1. **Build in phases.** Work only on the current phase. Never jump ahead.
2. **Before coding each phase, explain:** the problem, the design decision and why, alternatives you rejected, and a small example.
3. **Then implement** in small, readable pieces. No giant code dumps.
4. **After each phase, summarise:** what was built, common mistakes, edge cases, how to verify it works.
5. **Stop and wait** for the user to confirm before starting the next phase.
6. **Push back directly** if the user suggests something that's bad practice. Give the reason.
7. Prefer simple, production-style code over clever or over-engineered code.

## Hard rules
- **Classical ML only.** No neural networks, PyTorch, TensorFlow or Keras. Allowed: pandas, numpy, scipy, scikit-learn, and optionally `implicit` (ALS).
- **Never commit secrets.** The Steam API key lives in `.env` only. `.env` must be in `.gitignore`. Provide `.env.example` with a placeholder.
- **No data leakage.** Fit any normalisation or similarity using training data only, never the test set.
- **Fixed random seed** (`RANDOM_STATE = 42`) everywhere randomness is used.
- **Never recommend games the user already played.**
- Don't commit raw data files (`data/raw/` is gitignored).

## Dataset
- Kaggle "Steam Video Games", file `steam-200k.csv`, ~200k rows, ~12k users, ~5k games.
- **No header row.** Columns: `user_id, game, behavior, value, zero` — drop `zero`.
- ⚠️ **Trap:** `behavior == "purchase"` → `value` is always 1.0 (a flag, NOT hours).
  Only `behavior == "play"` rows have real hours. **Use play rows only.**
- Check for duplicate (user, game) rows and near-duplicate game names.

## Key design decisions
- **Playtime is implicit feedback, not a rating.** Raw hours are heavily long-tailed.
  - v1: `confidence = log1p(hours)`
  - v2: per-game normalisation (a user's playtime as a percentile among players of that game), because 10h in a short indie game ≠ 10h in Dota 2.
  - Compare both on the evaluation metric and keep the better one.
- **Sparse matrices** (`scipy.sparse.csr_matrix`) for the user × game matrix. It's >99% empty.
- **Keep the ID mappings** (user_id ↔ row index, game ↔ column index) in one place and reuse them.
- **Always compare to the popularity baseline.** A model that can't beat it is not useful, so say so honestly.

## Evaluation
- Keep only users with ≥ 5 played games.
- Per-user holdout: hide 20% of each user's games as the test set.
- Metrics: **Precision@10, Recall@10** (optionally coverage — how many distinct games ever get recommended).
- Report all models in one comparison table.

## Phases
| # | Phase | Output |
|---|-------|--------|
| 1 | Setup + data exploration | `notebooks/01_explore.ipynb`, user/game counts, sparsity, hours distribution |
| 2 | Cleaning + confidence score | `src/data.py`, `src/features.py` |
| 3 | Train/test split + popularity baseline + metrics | `src/evaluate.py`, `src/models/baseline.py` |
| 4 | Item-based KNN (cosine similarity) | `src/models/item_knn.py` |
| 5 | Matrix factorization (TruncatedSVD, optional ALS) + model comparison | `src/models/mf.py` |
| 6 | Fetch user's own library via Steam Web API, handle unknown games (cold start) | `src/steam_api.py` |
| 7 | Streamlit app + README with results table | `app/streamlit_app.py`, `README.md` |

## Project structure
```
steam-recommender/
├── data/
│   ├── raw/            # steam-200k.csv (gitignored)
│   └── processed/      # cleaned data, saved matrices
├── notebooks/          # exploration only, not core logic
├── src/
│   ├── config.py       # paths, RANDOM_STATE, K
│   ├── data.py         # loading + cleaning
│   ├── features.py     # confidence scores, sparse matrix, ID mappings
│   ├── evaluate.py     # split + Precision@K / Recall@K
│   ├── steam_api.py
│   └── models/
│       ├── baseline.py
│       ├── item_knn.py
│       └── mf.py
├── app/streamlit_app.py
├── tests/              # small pytest tests for metrics and cleaning
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Code style
- Python 3.10+, type hints on function signatures, short docstrings.
- Small functions that do one thing. Core logic goes in `src/`; notebooks only call it.
- All models share the same interface: `fit(train_matrix)` and `recommend(user_index, k) -> list[game_index]`.
- Use clear names (`user_game_matrix`, not `m`).

## Commands (Windows)
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
pytest
streamlit run app/streamlit_app.py
```
