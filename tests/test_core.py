"""Tests: automatic periods (synthetic + the three real cases), number validator, tone check."""
from pathlib import Path

import pandas as pd
import pytest

from ep_signing_agent.core import data, periods, texts


def fake_apps(rows):
    df = pd.DataFrame(rows, columns=["game_date", "team", "started"])
    df["game_date"] = pd.to_datetime(df.game_date)
    df["season"] = df.game_date.dt.year
    return df


def starts(season, team, first, n, every=5, started=True):
    d0 = pd.Timestamp(first)
    return [(d0 + pd.Timedelta(days=every * i), team, started) for i in range(n)]


def test_trade_splits_by_team():
    a = fake_apps(starts("2025", "MIL", "2025-04-01", 30) + starts("2026", "NYM", "2026-04-01", 20)
                  + starts("2026", "TB", "2026-07-10", 10))
    r = periods.detect(a)
    assert r["split_by"] == "team" and [p["n"] for p in r["periods"]] == [30, 20, 10] and r["ref"] == 0


def test_absence_wins_over_trade_and_trade_becomes_marker():
    a = fake_apps(starts("2025", "DET", "2025-04-01", 30) + starts("2026", "DET", "2026-04-01", 7)
                  + starts("2026", "DET", "2026-06-15", 8) + starts("2026", "LAD", "2026-07-25", 10))
    r = periods.detect(a)
    assert r["split_by"] == "absence" and [p["n"] for p in r["periods"]] == [30, 7, 18]
    assert len(r["team_changes"]) == 1


def test_role_change_moves_reference_to_2026():
    a = fake_apps(starts("2025", "COL", "2025-04-01", 25) + starts("2026", "COL", "2026-04-01", 30, 3, False)
                  + starts("2026", "MIL", "2026-08-05", 20, 2, False))
    r = periods.detect(a)
    assert r["role"] == "RP" and r["ref"] == 1


def test_short_segment_is_merged():
    a = fake_apps(starts("2025", "A", "2025-04-01", 30) + starts("2026", "A", "2026-04-01", 20)
                  + starts("2026", "B", "2026-09-20", 2))
    assert len(periods.detect(a)["periods"]) == 2


def test_number_validator_and_tone():
    allowed = texts.allowed_numbers("csw: 2025 28.8% | 2026 24.5%")
    assert texts.check_numbers("CSW fell to 24.5% (28.8% in 2025)", allowed) == []
    assert texts.check_numbers("CSW fell to 23.9%", allowed) == ["23.9"]
    assert texts.check_banned("El Peralta arreglado", "es") == ["arreglado"]
    assert texts.check_banned("his slot came back", "en") == []


REAL = Path(data.RAW)


@pytest.mark.skipif(not (REAL / "642547_2026.csv").exists(), reason="needs cached Statcast (run run_dry.py once)")
@pytest.mark.parametrize("pid,split,ns,ref", [(642547, "team", [33, 22, 10], 0),     # Peralta: NYM -> TB
                                              (669373, "absence", [31, 7, 19], 0),   # Skubal: elbow IL
                                              (622608, "team", [30, 34, 23], 1)])    # Senzatela: SP -> RP, COL -> MIL
def test_real_cases_match_the_hand_built_cards(pid, split, ns, ref):
    r = periods.detect(data.appearances(data.pitches(pid)))
    assert r["split_by"] == split and [p["n"] for p in r["periods"]] == ns and r["ref"] == ref
