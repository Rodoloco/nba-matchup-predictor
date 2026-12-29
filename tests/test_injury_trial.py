"""The injury trial: reading reports, building features, and staying separate."""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.features.injuries import build_injury_features, player_key
from src.ingestion.injury_reports import fetch_report, parse_report
from src.pipeline import cli, injury_trial, models, publish, steps
from src.pipeline.storage import Store
from tests.test_pipeline import TODAY, fake_logs, fake_players, fake_schedule

REPORT = """
                                  Injury Report: 03/01/26 09:00 AM

Game Date    Game Time    Matchup   Team                 Player Name         Current Status  Reason

03/01/2026   01:00 (ET)   SAS@NYK   San Antonio Spurs    Wright IV, McKinley Out     G League - Two-Way

                                                                                     Return to Competition
                                                         Plumlee, Mason      Out
                                                                                     Reconditioning

                                    NewYorkKnicks        Dončić, Luka        Questionable  Rest

             03:30 (ET)   LAC@BOS   LA Clippers                              NOT YET SUBMITTED

                                    Boston Celtics       Brown, Jaylen       Available     -
                                    Page 1 of 2
03/02/2026   07:00 (ET)   DEN@UTA   Denver Nuggets       Jokic, Nikola       Doubtful      Injury/Illness - Left Knee; Sprain
"""  # noqa: E501


def test_parse_report_carries_game_and_team_down():
    rows = parse_report(REPORT)
    assert rows["player_name"].tolist() == [
        "McKinley Wright IV", "Mason Plumlee", "Luka Dončić", "Jaylen Brown", "Nikola Jokic",
    ]
    assert rows["team"].tolist() == ["SAS", "SAS", "NYK", "BOS", "DEN"]
    assert rows["status"].tolist() == ["Out", "Out", "Questionable", "Available", "Doubtful"]
    assert rows["matchup"].tolist() == ["SAS@NYK"] * 3 + ["LAC@BOS", "DEN@UTA"]
    assert rows["reason"][1] == "Return to Competition Reconditioning"
    assert rows["report_time_et"].unique().tolist() == [pd.Timestamp("2026-03-01 09:00")]
    assert rows["game_date"].iloc[-1] == pd.Timestamp("2026-03-02")


def test_parse_report_rejects_a_changed_layout():
    with pytest.raises(ValueError):
        parse_report("Something else entirely")


@pytest.mark.parametrize(("a", "b"), [
    ("Luka Dončić", "Luka Doncic"), ("P.J. Washington", "PJ Washington"),
    ("Jaime Jaquez Jr.", "Jaime Jaquez"), ("McKinley Wright IV", "Mckinley Wright"),
])
def test_player_names_match_across_sources(a, b):
    assert player_key(a) == player_key(b)


class Response:
    def __init__(self, status_code, content=b"%PDF-1.4"):
        self.status_code, self.content = status_code, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_fetch_never_asks_for_a_report_after_9am():
    asked = []

    def get(url, timeout):
        asked.append(url.rsplit("Report_", 1)[1])
        return Response(403)

    assert fetch_report(date(2026, 3, 1), get, lambda s: None) is None
    assert fetch_report(date(2023, 3, 1), get, lambda s: None) is None
    assert asked[0] == "2026-03-01_09_00AM.pdf"
    assert "2023-03-01_08AM.pdf" in asked  # the 8:30 report, before labels changed
    assert not [a for a in asked if a > "2026-03-01_09_00AM.pdf"]


def test_fetch_raises_on_a_server_error_instead_of_recording_no_report():
    with pytest.raises(RuntimeError):
        fetch_report(date(2026, 3, 1), lambda url, timeout: Response(500), lambda s: None)


def _games(n):
    days = pd.date_range("2026-11-01", periods=n)
    return pd.DataFrame(
        {"game_id": [f"g{i}" for i in range(n)], "team_id": 1, "game_date": days, "season": "x"}
    )


def _box(n, star_out=()):
    return pd.DataFrame([
        {"game_id": f"g{i}", "team_id": 1, "player_name": p, "min": m, "pts": m}
        for i in range(n) for p, m in (("Star Man", 30), ("Role Man", 10))
        if not (p == "Star Man" and i in star_out)
    ])


def _injuries(n, out):
    days = pd.date_range("2026-11-01", periods=n)
    return pd.DataFrame([
        {"game_date": d, "team_id": 1, "player_name": "Star Man",
         "status": "Out" if i in out else "Available"} for i, d in enumerate(days)
    ])


def test_missing_share_is_weighted_by_minutes_and_fades_when_not_new():
    features = build_injury_features(
        _games(14), _box(14, range(2, 14)), _injuries(14, range(2, 14))
    ).set_index("game_id")
    assert features.loc["g1", "out_min"] == 0
    assert features.loc["g2", "out_min"] == pytest.approx(0.75)  # 30 of 40 usual minutes
    assert features.loc["g2", "new_out_min"] == pytest.approx(0.75)
    assert features.loc["g13", "out_min"] == pytest.approx(0.75)
    assert features.loc["g13", "new_out_min"] == pytest.approx(0)  # out for 10 games already


def test_injury_features_ignore_the_game_itself_and_later_ones():
    games, injuries = _games(8), _injuries(8, {3, 6})
    full = build_injury_features(games, _box(8, {3, 6}), injuries)
    box = _box(8, {3, 6})
    box.loc[box["game_id"].isin(["g5", "g6", "g7"]), ["min", "pts"]] = 48
    changed = build_injury_features(games, box, injuries)
    pd.testing.assert_frame_equal(full.head(5), changed.head(5))  # g1 to g5


def test_dates_without_a_report_are_left_out():
    injuries = _injuries(8, {3})
    injuries = injuries[injuries["game_date"] != pd.Timestamp("2026-11-05")]
    features = build_injury_features(_games(8), _box(8), injuries)
    assert "g4" not in set(features["game_id"])


def test_traded_player_stops_counting_for_the_old_team():
    games = pd.concat([_games(6), _games(6).assign(team_id=2, game_id=lambda d: "o" + d.game_id)])
    box = _box(6, {3, 4, 5})
    moved = pd.DataFrame([{"game_id": "og3", "team_id": 2, "player_name": "Star Man",
                           "min": 30, "pts": 30}])
    injuries = _injuries(6, {5})
    features = build_injury_features(games, pd.concat([box, moved]), injuries)
    assert features.set_index("game_id").loc["g5", "out_min"] == 0


# --- whole runs, with a fake API and fake reports

def fake_fetch(day):
    return str(day).encode()


def fake_text(pdf):
    """Every day, each team lists its starter: out on even days."""
    day = pd.Timestamp(pdf.decode())
    status = "Out" if day.day % 2 == 0 else "Available"
    lines = [f"Injury Report: {day:%m/%d/%y} 09:00 AM", f"{day:%m/%d/%Y}  07:00 (ET)"]
    for number, team in enumerate(("San Antonio Spurs", "Oklahoma City Thunder",
                                   "Los Angeles Lakers", "Boston Celtics"), start=1):
        lines.append(f"{team}   Team{number}, Starter   {status}   Rest")
    return "\n".join(lines)


def players(season):
    df = fake_players(season)
    return df.assign(PLAYER_NAME=df["PLAYER_NAME"] + " Team" + df["TEAM_ID"].astype(str),
                     MIN=df["PLAYER_NAME"].map({"Starter": 36, "Bench": 12}))


@pytest.fixture
def ready(tmp_path):
    store = Store(tmp_path)
    steps.ingest(store, TODAY, fake_logs, fake_schedule)
    steps.build_silver(store, TODAY)
    models.train(store, models.build_gold(store), 2026, "v1")
    steps.score(store, TODAY)
    steps.ingest_players(store, TODAY, players)
    # The fake team feed has points only, so build the player table alone.
    raw = steps._finished_games(store, "player_game_logs", TODAY)
    store.write(
        "silver/player_box_scores",
        steps.clean_box_scores(raw, steps._teams(raw), "player_id"),
    )
    return store


def test_trial_predicts_todays_games_beside_the_live_model(ready, capsys):
    before = ready.read("gold/predictions")
    injury_trial.run(ready, TODAY, False, fake_fetch, fake_text)
    trial = ready.read("gold/injury_trial").set_index("game_id")
    assert sorted(trial.index) == ["N1", "N2"]  # N3 is tomorrow: no report yet
    assert trial["trial_probability"].between(0, 1).all()
    live = before[before["prediction_date"] == pd.Timestamp(TODAY)].set_index("game_id")
    assert (trial["live_probability"] == live.loc[trial.index, "home_win_probability"]).all()
    assert (trial["home_out_min"] > 0.5).all()  # the 24th is an even day
    pd.testing.assert_frame_equal(ready.read("gold/predictions"), before)

    again = []
    injury_trial.run(ready, TODAY, False, lambda d: again.append(d), fake_text)
    assert again == []  # every report is downloaded once


def test_trial_grades_both_models_on_the_same_games(ready):
    injury_trial.run(ready, TODAY, False, fake_fetch, fake_text)
    assert injury_trial.compare(ready) is None  # nothing has finished yet
    logs = ready.read("silver/team_game_logs")
    played = logs.tail(4).assign(
        game_id=["N1", "N1", "N2", "N2"], team_id=[1, 2, 3, 4], win=[True, False, False, True]
    )
    ready.write("silver/team_game_logs", pd.concat([logs, played]))
    result = injury_trial.compare(ready)
    assert result["games"] == 2
    trial = ready.read("gold/injury_trial").set_index("game_id")["trial_probability"]
    right = int(trial["N1"] >= 0.5) + int(trial["N2"] < 0.5)
    assert result["trial_accuracy"] == right / 2


def test_missing_todays_report_is_asked_for_again_but_old_gaps_are_not(ready):
    injury_trial.ingest_reports(ready, TODAY, lambda d: None)
    asked = []
    injury_trial.ingest_reports(ready, TODAY, lambda d: asked.append(d))
    assert asked == [TODAY]


def test_no_report_today_means_no_trial_prediction(ready):
    injury_trial.run(
        ready, TODAY, False, lambda d: None if d == TODAY else fake_fetch(d), fake_text
    )
    assert not ready.has("gold/injury_trial")


def test_failed_trial_does_not_fail_the_run_and_nothing_is_published(ready, monkeypatch):
    store, alerts = ready, []

    def broken(*args, **kwargs):
        raise RuntimeError("the NBA site is down")

    for name in ("ingest", "build_silver", "ingest_players"):
        monkeypatch.setattr(steps, name, lambda *a: None)
    monkeypatch.setattr(steps, "build_box_scores", lambda *a: {})
    monkeypatch.setattr(publish, "publish", lambda *a: 0)
    monkeypatch.setattr(cli, "today_eastern", lambda: TODAY)
    monkeypatch.setattr(injury_trial, "run", broken)
    monkeypatch.setattr(cli, "notify_failure", lambda c, e: alerts.append(c))
    monkeypatch.setenv("NBA_DATA_DIR", str(store.root))
    assert cli.main(["daily"]) == 0
    assert alerts == ["injury trial"]


def test_website_file_does_not_read_the_trial():
    source = Path(publish.__file__).read_text()
    assert "injury" not in source


def test_no_report_list_is_readable(ready):
    injury_trial.ingest_reports(ready, TODAY, lambda d: None)
    gaps = json.loads(ready.path(injury_trial.NO_REPORT).read_text())
    assert gaps and str(TODAY) not in gaps
