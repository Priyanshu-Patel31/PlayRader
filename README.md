# PlayRader

A game recommender for Steam players built with **collaborative filtering on playtime**
(classical ML only: pandas, scikit-learn, scipy). Give it the games you've played and it
suggests games you haven't, either from your Steam library via the Steam Web API or from a
list you pick by hand.

## Results

Dataset: Kaggle "Steam Video Games" (`steam-200k.csv`). After keeping play rows only and users
with at least 5 played games: **2,436 users, 3,544 games, 99.8% sparse.** Each user's games are
split 80/20 (fixed seed 42). Metrics are averaged over all 2,436 users at K = 10.

| Model | Precision@10 | Recall@10 | Coverage |
|---|---|---|---|
| Popularity baseline | 0.0671 | 0.2001 | 0.9% |
| SVD (k=50, untuned) | 0.0617 | 0.1816 | 10.1% |
| SVD tuned (binary, k=5) | 0.0836 | 0.2452 | 2.7% |
| Item-KNN (n=50, untuned) | 0.0895 | 0.2894 | 34.2% |
| **Item-KNN tuned (binary, n=2000)** | **0.0939** | **0.3097** | 26.2% |

Full table, including the log and percentile score variants: `data/processed/results.csv`
(regenerate with `python -m src.run_comparison`).

### Is the ranking real? Repeated splits

A single split on about 2.4k users is noisy, so the three main models were re-evaluated on **5
different random 80/20 splits** (seeds 42-46). Values are mean ± std across splits.

| Model | Precision@10 | Recall@10 | Coverage |
|---|---|---|---|
| Popularity | 0.0675 ± 0.0008 | 0.2001 ± 0.0047 | 0.8% |
| SVD (binary, k=5) | 0.0843 ± 0.0013 | 0.2458 ± 0.0038 | 2.8% |
| **Item-KNN (binary, n=2000)** | **0.0949 ± 0.0013** | **0.3098 ± 0.0053** | 27.3% |

Item-KNN beat both other models on precision in 5 of 5 splits, and the gaps (about 0.01) are
roughly ten times the split-to-split spread (about 0.001). Caveat: the hyperparameters were tuned
on a validation split inside the seed-42 training data, so the tuned models' numbers on other
seeds are very slightly optimistic. Reproduce with `python -m src.cross_validate`.

### What the results say

- **Item-based KNN is the best model**, about 40% better than popularity in precision and 55% in
  recall.
- **SVD only beats popularity after tuning.** With its default 50 components it scored *below* the
  baseline. The data has only about 19 games per user, so extra components fit noise. A validation
  search picked k=5.
- **Binary "played / not played" beat playtime weighting.** `log1p(hours)` and per-game percentile
  scores never beat plain binary on this metric. The test question is "will the user play this game
  at all?", which binary matches directly. The weighted scores do give higher coverage (more varied
  recommendations) at a small cost in accuracy.
- **Tuning used a validation split inside the training data.** The test set was only used to report
  final numbers. Several first-guess optima sat at the edge of the search grid, so the grids were
  extended until the optimum was inside them.

## How it works

1. **Cleaning** (`src/data.py`): keep only `play` rows. In the raw file, `purchase` rows always
   have value 1.0, which is a flag and not hours. Exact duplicates are dropped and the rest summed.
2. **Features** (`src/features.py`): confidence scores (binary, `log1p(hours)`, per-game percentile,
   fit on training data only), one `IdMaps` object for user and game indices, and a sparse
   `csr_matrix`.
3. **Evaluation** (`src/evaluate.py`): per-user 80/20 holdout, Precision@K, Recall@K, coverage.
4. **Models** (`src/models/`): popularity, item-KNN (cosine similarity), and TruncatedSVD. All share
   `fit(train_matrix)` and `recommend(user_index, k)`.
5. **Explanations:** for each recommendation the app shows which of *your* games drove it
   ("because you played Portal, Half-Life 2"), computed from the item-KNN similarity scores.
6. **Steam integration** (`src/steam_api.py`): fetch a library, match game names after
   normalising punctuation and case, and handle cold start.

### Cold start

| Situation | Behaviour |
|---|---|
| At least one of your played games is in the dataset | Personalised item-KNN |
| None match, or your library is empty | Popularity fallback, clearly flagged in the app |
| Private profile | A clear error message |
| Games not in the dataset | Ignored for scoring, and listed in the app |

## Setup (Windows)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

1. Download `steam-200k.csv` from Kaggle and place it at `data/raw/steam-200k.csv`.
2. For the Steam ID tab, copy `.env.example` to `.env` and set `STEAM_API_KEY`
   (get one at https://steamcommunity.com/dev/apikey). The "Pick games" tab needs no key.

```bash
pytest                                  # run the tests
python -m src.run_comparison            # reproduce the results table
streamlit run app/streamlit_app.py      # launch the app
```

## Project structure

```
src/        config, data, features, evaluate, steam_api, tune_knn, tune_svd, run_comparison,
            cross_validate, check_steam (live API smoke test),
            metadata, bridge, bridge_eval (tested extension, not used by the app)
src/models/ baseline, item_knn, mf
app/        streamlit_app.py
tests/      pytest tests for cleaning, features, metrics, models, Steam API (mocked)
notebooks/  01_explore.ipynb (data exploration)
```

## Extension tested and not adopted: tag bridge for games missing from the dataset

**Idea.** A modern game you played (say Hollow Knight) is not in the 2016 dataset, so item-KNN
ignores it. Using SteamSpy user tags, map each such game to its most similar dataset games and add
those to your profile, weighted by tag similarity.

**What was built.** `src/metadata.py` maps dataset names to Steam appids (store search, exact name
match only, ambiguous names refused) and fetches tags, with on-disk caching and polite rate
limiting. `src/bridge.py` builds the tag-similarity index and the bridged profile.

**Coverage.** Steam's old app list endpoint is gone and SteamSpy's catalogue misses major games, so
names are matched one search at a time. On a random sample of 200 games, 64.5% mapped (58.5% of
plays). Failures are mostly delisted or renamed games. The 300 most-played games carry 62.6% of all
plays, and 66% of them got usable tags.

**Qualitative check on a real library.** 31 of 43 unmatched played games found a neighbour, and the
links looked sensible (Celeste to Super Meat Boy, Sniper Elite 4 to Sniper Elite 3, Resident Evil 7
to Outlast). Only 2 of the top 10 recommendations changed.

**Simulated test** (`python -m src.bridge_eval`). Hide some of each user's tagged training games as
if they were unknown, then compare predictions of their held-out games. Settings were fixed before
looking at results: 3 neighbours, minimum similarity 0.5. The random control adds random tagged
games with the same weights, to check that similarity matters. Values are precision@10 and
recall@10, averaged over 5 seeds and about 2,200 users each.

| Hidden | No bridge | Tag bridge | Random control | Nothing hidden |
|---|---|---|---|---|
| 50% (pre-set) | 0.0962 / 0.2836 | 0.0911 / 0.2720 | 0.0841 / 0.2376 | 0.0985 / 0.3030 |
| 90% (exploratory) | 0.0876 / 0.2373 | 0.0859 / 0.2473 | 0.0703 / 0.1791 | 0.0989 / 0.2988 |

- The bridge **beat the random control** in both settings (significant), so tag similarity does
  carry signal.
- It did **not beat doing nothing**. At 50% hidden it was significantly worse (precision -0.0051).
  At 90% hidden, a setting chosen after seeing the first result, the differences were not
  significant (precision -0.0017, recall +0.0100, 95% interval -0.0008 to +0.0209).
- **Decision:** not integrated into the app. The effect is not demonstrated, and it only reaches the
  roughly 300 tagged dataset games.

## Limitations

- **Small, old dataset.** The data is a 2016-era snapshot from about 11k users, and only 2,436
  users are in the evaluation. Differences of about 0.002 in precision are within noise.
- **The dataset is old, so modern libraries match poorly.** The data is a 2016-era snapshot. In a
  live test on a recent library, 13 of 56 played games (about 23%) matched, and most of the rest were
  released after the dataset (for example Hollow Knight, Cuphead, Days Gone). Those games are
  reported as "unknown" and ignored. The app works best for libraries of roughly 2010-2016 games.
- **Name matching is heuristic.** Names are compared as lowercase alphanumerics. As a fallback,
  trailing edition words (Legacy, Remastered, Definitive Edition, GOTY, Beta, and similar) are
  stripped, but never when that would be ambiguous. Different games stay separate ("Don't Starve"
  vs "Don't Starve Together", "Sniper Elite 3" vs "4").
- **Offline metrics only.** Precision and recall on hidden games measure "will they play it", not
  "will they enjoy it".
- **Only numeric SteamID64 is supported** (no vanity URLs). The live Steam API path is covered by
  mocked tests, and was also run end to end against a real account with
  `python -m src.check_steam <SteamID64>` (fetch, hours, matching, recommendations). The Streamlit
  Steam ID tab itself was only tested headlessly, not clicked through in a browser.
- **ALS (`implicit`) was not tried.** It is optional and often hard to install on Windows.
  TruncatedSVD covers the matrix-factorization comparison.
- **Coverage trade-off.** The tuned models are more accurate but lean more toward popular games.
