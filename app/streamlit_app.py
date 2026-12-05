"""Streamlit app: Steam game recommendations from your playtime.

Run:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `src` importable

import pandas as pd
import streamlit as st

from src.data import load_clean
from src.evaluate import filter_active_users
from src.features import build_id_maps, build_user_game_matrix
from src.models.baseline import PopularityRecommender
from src.models.item_knn import ItemKNNRecommender
from src.steam_api import (
    PrivateProfileError, RecommendationResult, SteamApiError, fetch_owned_games,
    load_api_key, recommend_for_library, validate_steam_id,
)

# Settings chosen on a validation split (see README / src/tune_knn.py).
N_NEIGHBORS = 2000
NUM_RECOMMENDATIONS = 10


@st.cache_resource(show_spinner="Training models (first run only)...")
def load_models():
    """Fit item-KNN and the popularity fallback once per server run."""
    plays = filter_active_users(load_clean())
    id_maps = build_id_maps(plays)
    matrix = build_user_game_matrix(plays.assign(played=1.0), id_maps, "played")
    return id_maps, ItemKNNRecommender(N_NEIGHBORS).fit(matrix), PopularityRecommender().fit(matrix)


def show_result(result: RecommendationResult) -> None:
    """Render recommendations plus how much we could trust them."""
    if result.used_popularity_fallback:
        st.warning("None of your played games are in our dataset, so these are just the most "
                   "popular games, not personalised.")
    else:
        st.success(f"Matched {result.n_matched_games} of your {result.n_library_games} played games.")
    for rank, game in enumerate(result.recommended_games, start=1):
        because = result.reasons.get(game)
        line = f"{rank}. {game}"
        if because:
            line += f"  \n*because you played: {', '.join(because)}*"   # two spaces + \n = line break
        st.write(line)
    if result.unknown_games:
        with st.expander(f"{len(result.unknown_games)} of your games are not in our data (ignored)"):
            st.write(", ".join(result.unknown_games))


def steam_id_tab(id_maps, model, fallback) -> None:
    steam_id = st.text_input("Your 17-digit SteamID64", placeholder="76561198000000000")
    st.caption("Your game details must be public. Find your ID at steamid.io.")
    if st.button("Recommend from my Steam library") and steam_id:
        try:
            library = fetch_owned_games(validate_steam_id(steam_id), load_api_key())
        except PrivateProfileError:
            st.error("Your game details are private. Set them to public in Steam privacy settings.")
            return
        except SteamApiError as error:
            st.error(str(error))
            return
        show_result(recommend_for_library(library, id_maps, model, fallback, NUM_RECOMMENDATIONS))


def manual_tab(id_maps, model, fallback) -> None:
    chosen = st.multiselect("Games you have played", id_maps.games)
    if st.button("Recommend from these games") and chosen:
        library = pd.DataFrame({"game": chosen, "hours": [1.0] * len(chosen)})
        show_result(recommend_for_library(library, id_maps, model, fallback, NUM_RECOMMENDATIONS))


def main() -> None:
    st.title("PlayRader")
    st.caption("Steam game recommender")
    st.write("Collaborative filtering on playtime: players who play what you play also play...")
    id_maps, model, fallback = load_models()
    steam_tab, pick_tab = st.tabs(["Steam ID", "Pick games (no API key needed)"])
    with steam_tab:
        steam_id_tab(id_maps, model, fallback)
    with pick_tab:
        manual_tab(id_maps, model, fallback)


main()
