"""Data layer: player lookup, Statcast download, per-appearance table, period profiles, league tables."""
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                     # the ep_signing_agent package
# writable place for downloads and outputs (Cloud Run only allows /tmp)
WORKDIR = Path(os.environ.get("EP_WORKDIR", "/tmp/ep_signing" if os.environ.get("K_SERVICE") else ROOT))
RAW = WORKDIR / "data_raw"
URL = ("https://baseballsavant.mlb.com/statcast_search/csv?all=true&type=details&hfGT=R%7C"
       "&player_type=pitcher&pitchers_lookup%5B%5D={pid}&hfSea={y}%7C")
YEARS = (2024, 2025, 2026)

WHIFF = ["swinging_strike", "swinging_strike_blocked", "foul_tip"]
SWING = WHIFF + ["foul", "hit_into_play", "foul_bunt", "missed_bunt", "bunt_foul_tip"]


def find_player(name: str) -> list[dict]:
    """Match a pitcher name (any order, accents ignored) in the 2024-26 Savant leaderboard."""
    import unicodedata

    def norm(s):
        return "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn").lower()

    lb = pd.read_csv(ROOT / "data" / "leaderboard_pitchers.csv")
    toks = norm(name).replace(",", " ").split()
    hit = lb[lb["name"].map(norm).map(lambda n: all(t in n for t in toks))]
    out = (hit.sort_values("year").groupby("player_id").tail(1)
           [["player_id", "name", "team", "year", "role", "player_age"]])
    return out.rename(columns={"player_id": "pid"}).to_dict("records")


def pull(pid: int, years=YEARS) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    rows = {}
    for y in years:
        f = RAW / f"{pid}_{y}.csv"
        if not f.exists():
            req = urllib.request.Request(URL.format(pid=pid, y=y), headers={"User-Agent": "EP-research"})
            f.write_bytes(urllib.request.urlopen(req, timeout=180).read())
        rows[y] = max(sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) - 1, 0)
    return rows


def pitches(pid: int, years=YEARS) -> pd.DataFrame:
    frames = [pd.read_csv(RAW / f"{pid}_{y}.csv", low_memory=False) for y in years
              if (RAW / f"{pid}_{y}.csv").exists()]
    d = pd.concat([f for f in frames if len(f)], ignore_index=True)
    d = d[d.game_type == "R"].copy()
    d["game_date"] = pd.to_datetime(d.game_date)
    d["season"] = d.game_date.dt.year
    d["team"] = np.where(d.inning_topbot == "Top", d.home_team, d.away_team)
    d["whiff"] = d.description.isin(WHIFF)
    d["swing"] = d.description.isin(SWING)
    d["csw"] = (d.description.eq("called_strike") | d.whiff).astype(int)
    d["xw"] = np.where(d.woba_denom == 1, d.estimated_woba_using_speedangle.fillna(d.woba_value), np.nan)
    d["wv"] = np.where(d.woba_denom == 1, d.woba_value, np.nan)
    d["is_pa"] = d.events.notna() & (d.events != "truncated_pa")
    return d


def appearances(d: pd.DataFrame) -> pd.DataFrame:
    """One row per game: role-agnostic (starts and relief outings)."""
    first = (d.groupby("game_pk").inning.min() == 1).rename("started")
    g = d.groupby(["game_pk", "game_date", "season", "team"]).agg(
        pitches=("csw", "size"), csw=("csw", "mean"), xw_sum=("xw", "sum"), w_sum=("wv", "sum"),
        pa=("woba_denom", "sum")).reset_index().join(first, on="game_pk")
    fb = d[d.pitch_type.isin(["FF", "SI"])].groupby("game_pk").agg(
        velo=("release_speed", "mean"), arm=("arm_angle", "mean"), ext=("release_extension", "mean"))
    ff = d[d.pitch_type == "FF"].groupby("game_pk").agg(spin=("release_spin_rate", "mean"), ivb=("pfx_z", "mean"))
    ff["ivb"] = 12 * ff["ivb"]
    a = g.join(fb, on="game_pk").join(ff, on="game_pk").sort_values("game_date").reset_index(drop=True)
    a["xwoba"] = a.xw_sum / a.pa
    a["woba"] = a.w_sum / a.pa
    return a


def profile(d: pd.DataFrame) -> dict:
    pa = d[d.is_pa]
    oz = ~d.zone.between(1, 9)
    ff = d[d.pitch_type == "FF"]
    bip = d[d.type == "X"]
    return dict(
        spin=ff.release_spin_rate.mean(), ivb=12 * ff.pfx_z.mean(),
        k=pa.events.isin(["strikeout", "strikeout_double_play"]).mean(),
        bb=pa.events.isin(["walk", "intent_walk"]).mean(),
        whiff=d.whiff.sum() / max(d.swing.sum(), 1), chase=(d.swing & oz).sum() / max(oz.sum(), 1),
        gb=(bip.bb_type == "ground_ball").mean() if len(bip) else np.nan,
        pa=int(len(pa)), mix={k: float(v) for k, v in d.pitch_type.value_counts(normalize=True).items()})


OUT_EVENTS = {"strikeout": 1, "field_out": 1, "force_out": 1, "sac_fly": 1, "sac_bunt": 1, "fielders_choice_out": 1,
              "double_play": 2, "grounded_into_double_play": 2, "strikeout_double_play": 2, "sac_fly_double_play": 2,
              "triple_play": 3, "caught_stealing_2b": 1, "caught_stealing_3b": 1, "caught_stealing_home": 1,
              "pickoff_caught_stealing_2b": 1, "pickoff_1b": 1, "pickoff_2b": 1, "other_out": 1}


def season_line(d: pd.DataFrame, season: int) -> dict:
    """Counting stats computable from Statcast (W-L and ERA come from outside sources)."""
    s = d[d.season == season]
    apps = appearances(s)
    pa = s[s.is_pa]
    outs = int(pa.events.map(OUT_EVENTS).fillna(0).sum())
    return dict(g=int(len(apps)), gs=int(apps.started.sum()), ip=f"{outs // 3}.{outs % 3}",
                k=int(pa.events.isin(["strikeout", "strikeout_double_play"]).sum()),
                bb=int(pa.events.isin(["walk", "intent_walk"]).sum()),
                teams="/".join(dict.fromkeys(apps.team)))


def league(season: int, role: str) -> dict:
    lg = pd.read_parquet(ROOT / "data" / "league_pitchers.parquet")
    lg = lg[(lg.season == season) & (lg.role == role) & (lg.pa >= (150 if role == "SP" else 60))]
    lb = pd.read_csv(ROOT / "data" / "leaderboard_pitchers.csv")
    lb = lb[(lb.year == season) & (lb.role == role)]
    out = {c: lg[c].dropna().to_numpy() for c in ["velo", "spin", "ivb", "ext", "k", "bb", "whiff", "chase", "csw", "xwoba"]}
    out["arm"] = lb.arm_angle.dropna().to_numpy()
    out["n"] = int(len(lg))
    return out
