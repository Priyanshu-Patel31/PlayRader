"""Tests for the Steam API module. No network: requests.get is mocked."""
import pandas as pd
import pytest
import requests
from scipy.sparse import csr_matrix

from src import steam_api
from src.features import build_id_maps
from src.models.baseline import PopularityRecommender
from src.models.item_knn import ItemKNNRecommender
from src.steam_api import (
    PrivateProfileError, SteamApiError, fetch_owned_games, recommend_for_library, validate_steam_id,
)

STEAM_ID = "76561198000000000"
SECRET = "SECRETKEY123"


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload, self.status_code = payload, status_code

    def json(self):
        return self._payload


def _mock_get(monkeypatch, payload=None, status_code=200, error=None):
    def fake_get(url, params, timeout):
        if error:
            raise error
        return FakeResponse(payload, status_code)
    monkeypatch.setattr(steam_api.requests, "get", fake_get)


# ---------- fetching ----------

def test_steam_id_validation():
    assert validate_steam_id(f" {STEAM_ID} ") == STEAM_ID
    for bad in ["abc", "1234", "7656119800000000x", ""]:
        with pytest.raises(SteamApiError):
            validate_steam_id(bad)


def test_fetch_converts_minutes_to_hours(monkeypatch):
    _mock_get(monkeypatch, {"response": {"game_count": 2, "games": [
        {"name": "Portal", "playtime_forever": 90}, {"name": "Dota 2", "playtime_forever": 0}]}})
    library = fetch_owned_games(STEAM_ID, SECRET)
    assert library["hours"].tolist() == [1.5, 0.0]


def test_fetch_keeps_appid(monkeypatch):
    _mock_get(monkeypatch, {"response": {"game_count": 1, "games": [
        {"appid": 620, "name": "Portal 2", "playtime_forever": 60}]}})
    assert fetch_owned_games(STEAM_ID, SECRET)["appid"].tolist() == [620]


def test_private_profile_raises(monkeypatch):
    _mock_get(monkeypatch, {"response": {}})
    with pytest.raises(PrivateProfileError):
        fetch_owned_games(STEAM_ID, SECRET)


def test_public_profile_with_no_games_is_empty_not_error(monkeypatch):
    _mock_get(monkeypatch, {"response": {"game_count": 0}})
    assert fetch_owned_games(STEAM_ID, SECRET).empty


def test_bad_key_and_http_errors(monkeypatch):
    _mock_get(monkeypatch, {}, status_code=403)
    with pytest.raises(SteamApiError, match="rejected"):
        fetch_owned_games(STEAM_ID, SECRET)
    _mock_get(monkeypatch, {}, status_code=500)
    with pytest.raises(SteamApiError, match="500"):
        fetch_owned_games(STEAM_ID, SECRET)


def test_network_error_never_leaks_the_api_key(monkeypatch):
    url_with_key = f"https://api.steampowered.com/...?key={SECRET}"
    _mock_get(monkeypatch, error=requests.ConnectionError(url_with_key))
    with pytest.raises(SteamApiError) as caught:
        fetch_owned_games(STEAM_ID, SECRET)
    assert SECRET not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


# ---------- recommending / cold start ----------

def _fitted_models():
    plays = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3, 4],
        "game": ["Portal", "Portal 2", "Portal", "Portal 2", "Portal", "Half-Life 2", "Dota 2"],
    })
    id_maps = build_id_maps(plays)
    train = csr_matrix([[0, 0, 1, 1], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 0]], dtype=float)
    # columns follow sorted names: Dota 2, Half-Life 2, Portal, Portal 2
    assert id_maps.games == ["Dota 2", "Half-Life 2", "Portal", "Portal 2"]
    knn = ItemKNNRecommender(n_neighbors=3).fit(train)
    popularity = PopularityRecommender().fit(train)
    return id_maps, knn, popularity


def test_punctuation_differences_still_match_and_played_game_is_excluded():
    id_maps, knn, popularity = _fitted_models()
    library = pd.DataFrame({"game": ["PORTAL", "Half Life 2!"], "hours": [3.0, 5.0]})
    result = recommend_for_library(library, id_maps, knn, popularity, k=2)
    assert result.n_matched_games == 2 and not result.unknown_games
    assert "Portal" not in result.recommended_games
    assert "Half-Life 2" not in result.recommended_games
    assert not result.used_popularity_fallback


def test_unknown_games_are_reported_not_invented():
    id_maps, knn, popularity = _fitted_models()
    library = pd.DataFrame({"game": ["Portal", "Brand New Indie"], "hours": [2.0, 9.0]})
    result = recommend_for_library(library, id_maps, knn, popularity, k=2)
    assert result.unknown_games == ["Brand New Indie"]
    assert "Brand New Indie" not in result.recommended_games
    assert result.n_library_games == 2 and result.n_matched_games == 1


def test_zero_hour_games_do_not_count_as_played():
    id_maps, knn, popularity = _fitted_models()
    library = pd.DataFrame({"game": ["Portal", "Dota 2"], "hours": [4.0, 0.0]})
    result = recommend_for_library(library, id_maps, knn, popularity, k=3)
    assert result.n_library_games == 1
    assert "Dota 2" in result.recommended_games      # owned but never played => still recommendable


def test_cold_start_falls_back_to_popularity():
    id_maps, knn, popularity = _fitted_models()
    for library in [pd.DataFrame({"game": ["Totally Unknown"], "hours": [10.0]}),
                    pd.DataFrame({"game": [], "hours": []})]:
        result = recommend_for_library(library, id_maps, knn, popularity, k=2)
        assert result.used_popularity_fallback
        assert result.recommended_games == ["Portal", "Portal 2"]   # most players first


# ---------- edition-suffix matching ----------

from src.data import edition_stripped_key
from src.steam_api import match_library_to_dataset


def test_edition_stripped_key_only_strips_trailing_words():
    same = [
        ("Grand Theft Auto V Legacy", "Grand Theft Auto V"),
        ("The Witcher 3: Wild Hunt — Remastered", "The Witcher 3 Wild Hunt"),
        ("Dead Island Riptide Definitive Edition", "Dead Island Riptide"),
        ("Horizon Zero Dawn™ Complete Edition", "Horizon Zero Dawn"),
        ("Don't Starve Together Beta", "Don't Starve Together"),
        ("Fallout 3 Game of the Year Edition", "Fallout 3"),
        ("Grand Theft Auto IV: The Complete Edition", "Grand Theft Auto IV"),
    ]
    for edition_name, base_name in same:
        assert edition_stripped_key(edition_name) == edition_stripped_key(base_name)
    # real titles containing edition-like words must be left alone
    for title in ["Special Forces", "Ultimate Marvel Heroes", "Gold Rush", "Complete the Mission"]:
        assert edition_stripped_key(title) == "".join(c for c in title.lower() if c.isalnum())


def _match(dataset_games, library_names):
    plays = pd.DataFrame({"user_id": [1] * len(dataset_games), "game": dataset_games})
    id_maps = build_id_maps(plays)
    library = pd.DataFrame({"game": library_names, "hours": [5.0] * len(library_names)})
    _, _, unknown, n_matched = match_library_to_dataset(library, id_maps, len(id_maps.games))
    return n_matched, unknown


def test_edition_variants_now_match_in_both_directions():
    n_matched, unknown = _match(
        ["Grand Theft Auto V", "Don't Starve Together Beta", "Dead Island Riptide"],
        ["Grand Theft Auto V Legacy", "Don't Starve Together", "Dead Island Riptide Definitive Edition"])
    assert n_matched == 3 and not unknown


def test_different_games_are_not_merged():
    # "Don't Starve Together" must not match plain "Don't Starve"; sequels stay separate
    n_matched, unknown = _match(["Don't Starve", "Sniper Elite 3"],
                                ["Don't Starve Together", "Sniper Elite 4"])
    assert n_matched == 0 and len(unknown) == 2


def test_ambiguous_stripped_match_is_refused():
    # Two dataset games collapse to the same stripped key -> we must not guess between them.
    n_matched, unknown = _match(["Foo Beta", "Foo Legacy"], ["Foo"])
    assert n_matched == 0 and unknown == ["Foo"]


def test_reasons_come_only_from_the_users_own_matched_games():
    id_maps, knn, popularity = _fitted_models()
    library = pd.DataFrame({"game": ["Portal"], "hours": [3.0]})
    result = recommend_for_library(library, id_maps, knn, popularity, k=2)
    assert result.reasons["Portal 2"] == ["Portal"]
    assert all(set(r) <= {"Portal"} for r in result.reasons.values())


def test_cold_start_has_no_reasons():
    id_maps, knn, popularity = _fitted_models()
    result = recommend_for_library(pd.DataFrame({"game": ["Nope"], "hours": [5.0]}),
                                   id_maps, knn, popularity, k=2)
    assert result.reasons == {}
