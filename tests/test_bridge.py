"""Tests for the tag bridge. No network: tags are supplied directly."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.bridge import TagIndex, bridged_vector
from src.features import build_id_maps
from src.models.item_knn import ItemKNNRecommender

TAGS = {
    "Dead Cells":   {"Roguelike": 900, "Platformer": 800, "Action": 500, "Indie": 400},
    "Celeste":      {"Platformer": 900, "Indie": 700, "Difficult": 500},
    "Portal":       {"Puzzle": 900, "Sci-fi": 600, "First-Person": 500},
    "Fallout 4":    {"Open World": 900, "RPG": 800, "Post-apocalyptic": 700},
}


def test_nearest_returns_similar_games_first_and_filters_weak_matches():
    index = TagIndex(TAGS)
    hollow_knight = {"Platformer": 1000, "Indie": 800, "Metroidvania": 700, "Difficult": 500}
    names = [game for game, _ in index.nearest(hollow_knight, k=3, min_similarity=0.3)]
    assert names[:2] == ["Celeste", "Dead Cells"]
    assert "Fallout 4" not in names and "Portal" not in names
    assert index.nearest({"Totally Unknown Tag": 10}) == []        # no shared vocabulary
    assert index.nearest({}) == []


def _setup():
    fillers = [f"Filler {i}" for i in range(6)]            # extra games so there are enough candidates
    plays = pd.DataFrame({"user_id": [1] * (len(TAGS) + len(fillers)), "game": list(TAGS) + fillers})
    id_maps = build_id_maps(plays)
    library = pd.DataFrame({
        "appid": [1, 2], "game": ["Portal", "Hollow Knight"], "hours": [5.0, 30.0]})
    index = TagIndex(TAGS)
    get_tags = lambda appid: {"Platformer": 1000, "Indie": 800, "Difficult": 500}
    return id_maps, library, index, get_tags


def test_bridged_vector_adds_neighbours_at_similarity_weight():
    id_maps, library, index, get_tags = _setup()
    vector, played, bridges = bridged_vector(library, id_maps, index, get_tags)
    assert [id_maps.games[i] for i in played] == ["Portal"]            # only the really-played game
    assert [name for name, _ in bridges["Hollow Knight"]][0] == "Celeste"
    celeste = vector[0, id_maps.game_to_index["Celeste"]]
    assert 0.5 <= celeste < 1.0                                        # similarity, not a full 1.0
    assert vector[0, id_maps.game_to_index["Portal"]] == 1.0


def test_bridged_neighbours_stay_recommendable_but_played_games_do_not():
    id_maps, library, index, get_tags = _setup()
    vector, played, _ = bridged_vector(library, id_maps, index, get_tags)
    n_games = len(id_maps.games)
    model = ItemKNNRecommender(n_neighbors=3).fit(csr_matrix(np.ones((3, n_games))))
    celeste, portal = id_maps.game_to_index["Celeste"], id_maps.game_to_index["Portal"]

    # Ask for exactly as many results as there are eligible games, so nothing is left to chance.
    default = model.recommend_for_vector(vector, k=n_games - len(vector.indices))
    explicit = model.recommend_for_vector(vector, k=n_games - len(played), exclude=played)
    assert celeste not in default            # default treats every vector entry as "played"
    assert celeste in explicit               # a bridged game is allowed back in
    assert portal not in explicit            # a really-played game is still excluded


def test_unknown_game_without_tags_is_reported_with_no_neighbours():
    id_maps, library, index, _ = _setup()
    _, _, bridges = bridged_vector(library, id_maps, index, get_tags=lambda appid: {})
    assert bridges["Hollow Knight"] == []


def test_simulation_bridge_never_targets_the_hidden_game_or_other_hidden_games():
    from src.bridge_eval import bridge_weights
    index = TagIndex(TAGS)
    hidden = ["Celeste", "Dead Cells"]                      # both platformers, each other's best match
    weights = bridge_weights(hidden, index, TAGS, forbidden=set(hidden))
    assert "Celeste" not in weights and "Dead Cells" not in weights
    assert all(0.0 < w <= 1.0 for w in weights.values())
