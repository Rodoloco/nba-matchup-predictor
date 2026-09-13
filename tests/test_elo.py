import pandas as pd

from src.features.engineer import ELO_BASE_RATING, compute_elo_ratings


def _two_game_fixture() -> pd.DataFrame:
    """Team 1 hosts team 2 and wins (game G0); team 2 then hosts team 1
    and wins (game G1). Elo should start both teams at base rating and
    update sequentially, not in one shot."""
    rows = [
        {"game_id": "G0", "team_id": 1, "opponent_id": 2, "is_home": True,
         "win": True, "game_date": pd.Timestamp("2023-10-25")},
        {"game_id": "G0", "team_id": 2, "opponent_id": 1, "is_home": False,
         "win": False, "game_date": pd.Timestamp("2023-10-25")},
        {"game_id": "G1", "team_id": 2, "opponent_id": 1, "is_home": True,
         "win": True, "game_date": pd.Timestamp("2023-10-27")},
        {"game_id": "G1", "team_id": 1, "opponent_id": 2, "is_home": False,
         "win": False, "game_date": pd.Timestamp("2023-10-27")},
    ]
    return pd.DataFrame(rows)


def test_first_game_uses_base_rating_for_both_teams():
    df = _two_game_fixture()
    elo = compute_elo_ratings(df)
    g0 = df.assign(elo=elo).set_index(["game_id", "team_id"])["elo"]
    assert g0[("G0", 1)] == ELO_BASE_RATING
    assert g0[("G0", 2)] == ELO_BASE_RATING


def test_elo_updates_after_game_and_is_used_as_pregame_value_next_game():
    df = _two_game_fixture()
    elo = compute_elo_ratings(df)
    by_key = df.assign(elo=elo).set_index(["game_id", "team_id"])["elo"]

    # Team 1 won G0 as favored home team -> rating rises above base.
    # That new (higher) rating must be the pre-game value it carries into G1.
    assert by_key[("G1", 1)] > ELO_BASE_RATING
    # Team 2 lost G0 -> rating drops below base, carried into G1.
    assert by_key[("G1", 2)] < ELO_BASE_RATING


def test_elo_is_symmetric_zero_sum_per_game():
    """Whatever the winner gains, the loser loses -- ratings shift by k
    times complementary expected/actual values, so the sum of both teams'
    rating deltas each game is (numerically) zero."""
    df = _two_game_fixture()
    elo = compute_elo_ratings(df)
    by_key = df.assign(elo=elo).set_index(["game_id", "team_id"])["elo"]

    delta_1 = by_key[("G1", 1)] - by_key[("G0", 1)]
    delta_2 = by_key[("G1", 2)] - by_key[("G0", 2)]
    assert abs(delta_1 + delta_2) < 1e-9
