"""Automatic period detection for a pitcher's card.

Rules (fixed, so every card is built the same way):
  * Baseline = previous full season (2025).
  * Role = SP if he started at least half of his games in a season, else RP.
  * 2026 is split at in-season absences of 14+ days (injured list or similar). If there is
    no such absence, it is split at team changes (trade, waiver claim). The other kind of
    event is still drawn on the chart as a marker.
  * A 2026 segment with fewer than 3 appearances is merged into the previous one.
  * Reference period for colors and tests = 2025, unless his 2026 role differs from his
    2025 role (e.g., starter converted to reliever): then the first 2026 period is the
    reference and 2025 is shown as context only.
"""
import pandas as pd

ABSENCE_DAYS = 14
MIN_APPS = 3


def role_of(apps: pd.DataFrame) -> str:
    return "SP" if apps.started.mean() >= 0.5 else "RP"


def detect(apps: pd.DataFrame, base_season=2025, season=2026) -> dict:
    a = apps[apps.season.isin([base_season, season])].sort_values("game_date").reset_index(drop=True)
    cur = a[a.season == season].reset_index(drop=True)
    base = a[a.season == base_season]
    gaps = cur.game_date.diff().dt.days
    absences = [dict(start=str(cur.game_date[i - 1].date()), end=str(cur.game_date[i].date()), days=int(gaps[i]))
                for i in range(1, len(cur)) if gaps[i] >= ABSENCE_DAYS]
    team_changes = [dict(date=str(cur.game_date[i].date()), frm=cur.team[i - 1], to=cur.team[i])
                    for i in range(1, len(cur)) if cur.team[i] != cur.team[i - 1]]
    cut_idx = ([i for i in range(1, len(cur)) if gaps[i] >= ABSENCE_DAYS] if absences
               else [i for i in range(1, len(cur)) if cur.team[i] != cur.team[i - 1]])
    split_by = "absence" if absences else ("team" if team_changes else "none")

    bounds = [0] + cut_idx + [len(cur)]
    segs = [cur.iloc[bounds[k]:bounds[k + 1]] for k in range(len(bounds) - 1)]
    merged = []
    for s in segs:
        if merged and len(s) < MIN_APPS:
            merged[-1] = pd.concat([merged[-1], s])
        else:
            merged.append(s)
    if len(merged) > 1 and len(merged[0]) < MIN_APPS:
        merged[1] = pd.concat([merged[0], merged[1]]); merged = merged[1:]

    def label(s, k):
        teams = "/".join(dict.fromkeys(s.team))
        if split_by == "absence" and len(merged) > 1:
            tag = ["pre", "post"][min(k, 1)] if len(merged) == 2 else f"part {k + 1}"
            return {"en": f"2026 {tag}-absence", "es": f"2026 {'pre' if k == 0 else 'post'}-ausencia"} \
                if len(merged) == 2 else {"en": f"2026 {teams} {tag}", "es": f"2026 {teams} parte {k + 1}"}
        return {"en": f"2026 {teams}", "es": f"2026 {teams}"}

    periods = [dict(key="base", label={"en": f"{base_season}", "es": f"{base_season}"},
                    start=f"{base_season}-01-01", end=f"{base_season}-12-31", n=int(len(base)),
                    teams="/".join(dict.fromkeys(base.team)), role=role_of(base) if len(base) else None)]
    for k, s in enumerate(merged):
        periods.append(dict(key=f"p{k + 1}", label=label(s, k), start=str(s.game_date.min().date()),
                            end=str(s.game_date.max().date()), n=int(len(s)),
                            teams="/".join(dict.fromkeys(s.team)), role=role_of(s)))
    role26 = role_of(cur)
    ref = 0 if periods[0]["role"] == role26 else 1
    if periods[0]["role"] and periods[0]["role"] != role26:
        periods[0]["label"] = {"en": f"{base_season} ({periods[0]['role']})", "es": f"{base_season} ({periods[0]['role']})"}
    return dict(role=role26, ref=ref, split_by=split_by, absences=absences, team_changes=team_changes, periods=periods)
