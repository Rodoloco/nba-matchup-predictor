"""End-to-end tests for the home-server pipeline, with a fake API and S3."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import ELO_BASE_RATING, _elo_walk, build_matchup_features
from src.modeling.dataset import FEATURE_COLUMNS
from src.modeling.state import build_scoring_frame
from src.pipeline import cli, models, publish, steps
from src.pipeline.seasons import current_season_start_year, required_seasons
from src.pipeline.storage import Store, sync_to_s3
from src.quality.checks import DataQualityError
from src.transform.clean import BOX_SCORE_STATS

TODAY = date(2026, 12, 24)
TEAMS = {1: "SAS", 2: "OKC", 3: "LAL", 4: "BOS"}


def fake_logs(season: str) -> pd.DataFrame:
    year = int(season[:4])
    rng = np.random.default_rng(year)
    rows = []
    for day in range(40):
        order = rng.permutation(list(TEAMS))
        for n, (home, away) in enumerate([order[:2], order[2:]]):
            points = {home: 105 + 3 * (4 - home), away: 102 + 3 * (4 - away)}
            points = {t: int(p + rng.integers(-12, 13)) for t, p in points.items()}
            if points[home] == points[away]:
                points[home] += 1
            for team, other, sep in [(home, away, "vs."), (away, home, "@")]:
                rows.append({
                    "SEASON_ID": f"2{year}", "TEAM_ID": team, "TEAM_ABBREVIATION": TEAMS[team],
                    "GAME_ID": f"{year}{day:03d}{n}",
                    "GAME_DATE": str(date(year, 10, 25) + pd.Timedelta(days=day)),
                    "MATCHUP": f"{TEAMS[team]} {sep} {TEAMS[other]}",
                    "WL": "W" if points[team] > points[other] else "L", "PTS": points[team],
                })
    return pd.DataFrame(rows)


def fake_schedule(start_date, statuses=(1, 1, 1)) -> pd.DataFrame:
    games = [("N1", 0, 1, 2), ("N2", 0, 3, 4), ("N3", 1, 1, 3)]
    rows = [
        {"GAME_ID": g, "GAME_DATE_EST": f"{start_date + pd.Timedelta(days=d)}T00:00:00",
         "HOME_TEAM_ID": h, "VISITOR_TEAM_ID": a, "GAME_STATUS_ID": s}
        for (g, d, h, a), s in zip(games, statuses, strict=True)
    ]
    return pd.DataFrame(rows + rows[:1])  # the real API repeats rows


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path)
    steps.ingest(store, TODAY, fake_logs, fake_schedule)
    steps.build_silver(store, TODAY)
    return store


@pytest.fixture
def trained(store):
    models.train(store, models.build_gold(store), 2026, "v1")
    return store


def test_season_rolls_over_in_october():
    assert current_season_start_year(date(2026, 9, 30)) == 2025
    assert current_season_start_year(date(2026, 10, 1)) == 2026
    assert required_seasons(TODAY)[0] == "2020-21"
    assert required_seasons(TODAY)[-1] == "2026-27"


def test_ingest_only_refetches_current_season(store):
    fetched = []
    steps.ingest(store, TODAY, lambda s: fetched.append(s) or fake_logs(s), fake_schedule)
    assert fetched == ["2026-27"]


def test_ingest_rejects_a_truncated_response(store):
    with pytest.raises(DataQualityError):
        steps.ingest(store, TODAY, lambda s: fake_logs(s).head(4), fake_schedule)
    assert len(store.latest("bronze/team_game_logs/2026-27")) == 160


def fake_players(season: str) -> pd.DataFrame:
    """Two players per team per game, splitting the team's points."""
    logs = fake_logs(season).assign(**{s.upper(): 1 for s in BOX_SCORE_STATS if s != "pts"})
    starter = logs.assign(
        PLAYER_ID=logs["TEAM_ID"] * 10, PLAYER_NAME="Starter", PTS=logs["PTS"] - 9
    )
    bench = logs.assign(PLAYER_ID=logs["TEAM_ID"] * 10 + 1, PLAYER_NAME="Bench", PTS=9)
    return pd.concat([starter, bench], ignore_index=True)


def test_snapshots_keep_every_version_and_skip_repeats(tmp_path):
    store = Store(tmp_path)
    first, second = pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [2]})
    at = pd.Timestamp("2026-12-24 13:00", tz="UTC")
    assert store.add_snapshot("x", first, at)
    assert not store.add_snapshot("x", first, at + pd.Timedelta(hours=1))
    assert store.add_snapshot("x", second, at + pd.Timedelta(hours=2))
    assert [store.read(n)["a"].item() for n in store.snapshots("x")] == [1, 2]
    assert store.latest("x")["_fetched_at"].item() == at + pd.Timedelta(hours=2)
    with pytest.raises(FileExistsError):
        store.add_snapshot("x", first, at)
    assert store.read(store.snapshots("x")[0])["a"].item() == 1


def test_snapshot_ignores_row_order_and_column_type(tmp_path):
    store = Store(tmp_path)
    df = pd.DataFrame({"a": pd.Series([1, 2], dtype=object), "b": ["x", None]})
    at = pd.Timestamp("2026-12-24 13:00", tz="UTC")
    assert store.add_snapshot("x", df, at)
    assert not store.add_snapshot("x", df.iloc[::-1], at + pd.Timedelta(hours=1))
    assert store.add_snapshot("x", df.assign(a=[2, 1]), at + pd.Timedelta(hours=2))


def test_box_scores_add_up_to_team_points(store):
    # The fake team feed has points only, so give it the other columns too.
    for season in required_seasons(TODAY):
        full = fake_logs(season).assign(**{s.upper(): 1 for s in BOX_SCORE_STATS if s != "pts"})
        store.add_snapshot(
            f"bronze/team_game_logs/{season}", full, pd.Timestamp.now(tz="UTC")
        )
    steps.ingest_players(store, TODAY, fake_players)
    counts = steps.build_box_scores(store, TODAY)
    assert counts == {"team": 160 * 7, "player": 320 * 7}
    keys = ["game_id", "team_id"]
    team = store.read("silver/team_box_scores").set_index(keys)["pts"].sort_index()
    players = store.read("silver/player_box_scores").groupby(keys)["pts"].sum()
    assert (team == players).all()


def test_predictions_are_probabilities_for_every_candidate(store):
    frame = models.build_gold(store)
    for name in models.CANDIDATES:
        p = models.predict_home_win(models._fit(name, frame), frame)
        assert ((p > 0) & (p < 1)).all()
        assert len(np.unique(p)) > 10


def test_started_games_keep_their_original_prediction(trained):
    first = steps.score(trained, TODAY)
    assert set(first["game_id"]) == {"N1", "N2", "N3"}
    trained.add_snapshot(
        "bronze/schedule", fake_schedule(TODAY, statuses=(3, 2, 1)), pd.Timestamp.now(tz="UTC")
    )
    steps.score(trained, TODAY, now=pd.Timestamp("2027-01-01", tz="UTC"))
    saved = trained.read("gold/predictions").set_index("game_id")
    assert saved.index.is_unique
    before = first.set_index("game_id")["scored_at"]
    assert saved.loc["N1", "scored_at"] == before["N1"]
    assert saved.loc["N2", "scored_at"] == before["N2"]
    assert saved.loc["N3", "scored_at"] != before["N3"]


def test_track_record_grades_finished_games(trained):
    steps.score(trained, TODAY)
    assert steps.track_accuracy(trained) is None
    logs = trained.read("silver/team_game_logs")
    result = logs.head(1).assign(game_id="N1", team_id=1, win=True)
    trained.write("silver/team_game_logs", pd.concat([logs, result]))
    assert steps.track_accuracy(trained)["games"] == 1


def test_rest_days_count_scheduled_games_in_between(store):
    games = pd.DataFrame({
        "game_id": ["N1", "N3"], "game_date": pd.to_datetime(["2026-12-24", "2026-12-25"]),
        "home_team_id": [1, 1], "away_team_id": [2, 3],
    })
    frame = build_scoring_frame(games, store.read("silver/team_game_logs")).set_index("game_id")
    assert frame.loc["N3", "home_rest_days"] == 1
    assert bool(frame.loc["N3", "home_is_back_to_back"])


def test_scoring_features_match_training_features(store):
    """The same game must get the same features from both code paths."""
    logs = store.read("silver/team_game_logs")
    day = logs["game_date"].max()
    games = logs[(logs["game_date"] == day) & logs["is_home"]]
    games = games.rename(columns={"team_id": "home_team_id", "opponent_id": "away_team_id"})
    scoring = build_scoring_frame(games, logs[logs["game_date"] < day]).set_index("game_id")
    training = build_matchup_features(logs).set_index(["game_id", "team_id"])
    for game_id, row in scoring.iterrows():
        for side in ("home", "away"):
            expected = training.loc[(game_id, row[f"{side}_team_id"])]
            for col in FEATURE_COLUMNS:
                assert float(row[f"{side}_{col}"]) == pytest.approx(float(expected[col])), col


def test_neutral_site_game_has_no_home_advantage():
    game = pd.DataFrame({
        "game_id": ["G", "G"], "team_id": [1, 2], "opponent_id": [2, 1],
        "is_home": [False, False], "win": [True, False],
        "game_date": pd.to_datetime(["2026-11-07"] * 2),
    })
    pre, final = _elo_walk(game)
    assert pre == {("G", 1): ELO_BASE_RATING, ("G", 2): ELO_BASE_RATING}
    assert final == {1: 1510.0, 2: 1490.0}


@pytest.fixture
def page_store(trained):
    for season in required_seasons(TODAY):
        full = fake_logs(season).assign(**{s.upper(): 1 for s in BOX_SCORE_STATS if s != "pts"})
        full["TEAM_NAME"] = "Team " + full["TEAM_ABBREVIATION"]
        trained.add_snapshot(f"bronze/team_game_logs/{season}", full, pd.Timestamp.now(tz="UTC"))
    schedule = fake_schedule(TODAY).assign(GAME_STATUS_TEXT="7:00 pm ET", ARENA_NAME=None)
    trained.add_snapshot("bronze/schedule", schedule, pd.Timestamp.now(tz="UTC"))
    steps.ingest_players(trained, TODAY, fake_players)
    steps.build_box_scores(trained, TODAY)
    steps.score(trained, TODAY)
    return trained


def test_team_page_matches_the_data(page_store):
    page = publish.build_team_page(page_store, team_id=2)
    logs = page_store.read("silver/team_game_logs")
    ours = logs[(logs["team_id"] == 2) & (logs["season"] == "2026-27")]
    assert page["summary"]["record"] == {
        "wins": int(ours["win"].sum()), "losses": int((~ours["win"]).sum())
    }
    assert len(page["games"]) == len(ours)
    assert sum(p["pts"] for p in page["last_game"]["players"]) == page["last_game"]["points"]
    # Team 2 is away in N1, so its chance is the other side of the home team's.
    home = page_store.read("gold/predictions").set_index("game_id")["home_win_probability"]
    assert [g["is_home"] for g in page["upcoming"]] == [False]
    assert page["upcoming"][0]["win_probability"] == pytest.approx(1 - home["N1"], abs=0.001)
    assert page["track_record"]["live_league"] is None


def test_track_record_shows_misses_from_the_teams_side(page_store):
    logs = page_store.read("silver/team_game_logs")
    home = page_store.read("gold/predictions").set_index("game_id")["home_win_probability"]
    upset = bool(home["N1"] < 0.5)  # make the prediction wrong
    result = logs.head(1).assign(game_id="N1", team_id=1, win=upset)
    page_store.write("silver/team_game_logs", pd.concat([logs, result]))
    steps.track_accuracy(page_store)
    page_store.write("silver/team_game_logs", logs)
    record = publish.build_team_page(page_store, team_id=2)["track_record"]
    assert record["live_team"]["correct"] == 0
    assert record["recent"][0]["correct"] is False
    assert record["recent"][0]["won"] is (not upset)


def test_conference_rank_reports_ties():
    names = {i: {"abbreviation": a, "name": a} for i, a in enumerate(["SAS", "OKC", "LAL", "BOS"])}
    wins = {0: [1, 1, 0], 1: [1, 1, 0], 2: [0, 0, 0], 3: [1, 1, 1]}
    league = pd.DataFrame(
        [{"team_id": t, "win": bool(w)} for t, results in wins.items() for w in results]
    )
    west = "Western Conference"
    rank = publish._conference_rank
    assert rank(league, names, 0) == {"name": west, "rank": 1, "tied": True}
    assert rank(league, names, 2) == {"name": west, "rank": 3, "tied": False}
    assert rank(league, names, 3)["name"] == "Eastern Conference"


def test_strengths_rank_the_better_team_first():
    line = {"season": "2026-27", "fta": 0, "fga": 100}
    good = {"team_id": 1, "opponent_id": 2, "fgm": 50, "fg3m": 10, "tov": 0, "oreb": 20, "dreb": 30}
    bad = {"team_id": 2, "opponent_id": 1, "fgm": 40, "fg3m": 0, "tov": 25, "oreb": 10, "dreb": 30}
    old = {**line, **bad, "season": "2025-26", "fgm": 100}
    box = pd.DataFrame([{**line, **good}, {**line, **bad}, old])
    result = publish._strengths(box, 1, "2026-27")
    values = {name: s["value"] for name, s in result["ranked"].items()}
    assert result["teams"] == 2
    assert values == {
        "shooting": 0.55, "opponent_shooting": 0.4, "turnovers": 0.0,
        "forced_turnovers": 0.2, "offensive_rebounding": 0.4, "defensive_rebounding": 0.75,
    }
    assert {s["league_rank"] for s in result["ranked"].values()} == {1}
    losing = publish._strengths(box, 2, "2026-27")["ranked"]
    assert {s["league_rank"] for s in losing.values()} == {2}


def test_record_by_opponent_and_recent_scoring():
    league = pd.DataFrame(
        [(1, 2, True), (1, 3, False), (1, 3, True), (2, 1, False), (3, 1, True), (3, 2, True),
         (3, 1, False)],
        columns=["team_id", "opponent_id", "win"],
    )
    split = publish._by_opponent(league[league["team_id"] == 1], league)
    assert split["winning_teams"] == {"wins": 1, "losses": 1}
    assert split["other_teams"] == {"wins": 1, "losses": 0}

    box = pd.DataFrame(
        [{"player_id": p, "player_name": n, "team_id": 1, "season": "S", "game_id": g,
          **dict.fromkeys(publish.PLAYER_STATS, 0), "pts": pts}
         for p, n, g, pts in [(7, "A", "g1", 10), (7, "A", "g2", 20), (8, "B", "g1", 4)]]
    )
    first, second = publish._players(box, 1, "S", {"g2"})
    assert (first["pts"], first["last_10"]) == (15.0, {"games": 1, "pts": 20.0})
    assert second["last_10"] is None


def test_publish_uploads_only_the_page(page_store, monkeypatch):
    calls = []

    class FakeS3:
        def put_object(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(publish.build_team_page, "__defaults__", (1,))
    publish.publish(page_store, "public", FakeS3())
    assert [c["Key"] for c in calls] == ["spurs.json"]
    assert json.loads(calls[0]["Body"])["team"]["abbreviation"] == "SAS"


def test_s3_sync_uploads_only_changes(tmp_path):
    class FakeS3:
        keys = []

        def put_object(self, Bucket, Key, Body):
            self.keys.append(Key)

    store = Store(tmp_path)
    store.write_bytes("a/x.txt", b"1")
    store.write_bytes(".lock", b"")
    assert sync_to_s3(store, "bucket", "nba", FakeS3()) == ["nba/a/x.txt"]
    assert sync_to_s3(store, "bucket", "nba", FakeS3()) == []
    store.write_bytes("a/x.txt", b"2")
    assert sync_to_s3(store, "bucket", "nba", FakeS3()) == ["nba/a/x.txt"]


def test_failed_run_returns_nonzero_and_alerts(tmp_path, monkeypatch):
    alerts = []
    monkeypatch.setenv("NBA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "run", lambda *a: 1 / 0)
    monkeypatch.setattr(cli, "notify_failure", lambda c, e: alerts.append((c, type(e))))
    assert cli.main(["daily"]) == 1
    assert alerts == [("daily", ZeroDivisionError)]
