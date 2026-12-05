"""Tests for metadata collection. No network: _get_json and sleep are mocked."""
import pandas as pd
import pytest

from src import metadata
from src.metadata import (
    coverage_summary, fetch_app_tags, map_games_to_appids, pick_appid, search_store,
)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(metadata.time, "sleep", lambda seconds: None)


def _r(appid, name, type_="app"):
    return {"id": appid, "name": name, "type": type_}


def test_picks_only_the_exact_name_out_of_noisy_search_results():
    results = [_r(440, "Team Fortress 2"), _r(1, "Team Fortress 2 Classified"), _r(2, "Team Fortress 2 Legacy")]
    assert pick_appid("Team Fortress 2", results) == ("ok", 440)


def test_punctuation_and_trademark_symbols_are_ignored():
    assert pick_appid("Sid Meier's Civilization V", [_r(8930, "Sid Meier's Civilization\u00ae V")]) == ("ok", 8930)


def test_edition_variant_is_a_fallback_after_exact():
    assert pick_appid("Grand Theft Auto V", [_r(271590, "Grand Theft Auto V Legacy")]) == ("ok", 271590)


def test_ambiguous_names_are_refused_not_guessed():
    assert pick_appid("Doom", [_r(10, "Doom"), _r(11, "DOOM")]) == ("ambiguous", None)


def test_soundtracks_dlc_and_unrelated_results_are_not_matches():
    results = [_r(323180, "Portal 2 Soundtrack"), _r(5, "Portal 2", type_="dlc")]
    assert pick_appid("Portal 2", results) == ("unmatched", None)
    assert pick_appid("Portal 2", []) == ("unmatched", None)


def test_map_games_to_appids_splits_the_three_outcomes():
    fake_results = {"A": [_r(1, "A")], "B": [_r(2, "B"), _r(3, "b")], "C": []}
    mapping, unmatched, ambiguous = map_games_to_appids(["A", "B", "C"], search=fake_results.__getitem__)
    assert mapping == {"A": 1} and ambiguous == ["B"] and unmatched == ["C"]


def test_store_search_is_cached_after_first_call(monkeypatch, tmp_path):
    calls = []
    def fake_get_json(url, params):
        calls.append(params["term"])
        return {"items": [{"id": 620, "name": "Portal 2", "type": "app"}]}
    monkeypatch.setattr(metadata, "_get_json", fake_get_json)
    first = search_store("Portal 2", cache_dir=tmp_path)
    second = search_store("Portal 2", cache_dir=tmp_path)
    assert first == second == [{"id": 620, "name": "Portal 2", "type": "app"}]
    assert calls == ["Portal 2"]                           # second call came from disk


def test_tags_are_cached_and_empty_list_means_no_tags(monkeypatch, tmp_path):
    responses = {620: {"tags": {"Puzzle": 100, "Co-op": 50}}, 999: {"tags": []}}
    calls = []
    def fake_get_json(url, params):
        calls.append(params["appid"])
        return responses[params["appid"]]
    monkeypatch.setattr(metadata, "_get_json", fake_get_json)
    assert fetch_app_tags(620, tmp_path) == {"Puzzle": 100, "Co-op": 50}
    assert fetch_app_tags(620, tmp_path) == {"Puzzle": 100, "Co-op": 50}
    assert fetch_app_tags(999, tmp_path) == {}             # SteamSpy sends [] when untagged
    assert calls == [620, 999]


def test_coverage_counts_games_and_interactions_separately():
    counts = pd.Series({"Hit": 90, "Rare1": 5, "Rare2": 5})   # players per game
    summary = coverage_summary(counts, {"Hit"})
    assert summary["share_of_games"] == pytest.approx(1 / 3)
    assert summary["share_of_interactions"] == pytest.approx(0.9)
