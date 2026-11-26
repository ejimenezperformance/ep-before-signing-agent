"""Build a card spec from a signing, run the analysis, render, and check the EP checklist."""
import json
import re
from pathlib import Path

import pandas as pd

from . import analysis, cards, data, periods, texts

ROOT = Path(__file__).resolve().parents[1]
WORK = data.WORKDIR / "work"


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def absences_2024_26(apps):
    out = []
    for season, g in apps.groupby("season"):
        g = g.sort_values("game_date")
        gaps = g.game_date.diff().dt.days
        for i in range(1, len(g)):
            if gaps.iloc[i] >= periods.ABSENCE_DAYS:
                out.append(dict(season=int(season), start=str(g.game_date.iloc[i - 1].date()),
                                end=str(g.game_date.iloc[i].date()), days=int(gaps.iloc[i])))
    return out


def prepare(pid: int, deal_en: str, deal_es: str, aav: str = "", record_era: str = "") -> dict:
    """Step 1: data + automatic periods + context. Saves work/<slug>/spec.json (texts empty)."""
    info = data.pull(pid)
    d = data.pitches(pid)
    apps = data.appearances(d)
    det = periods.detect(apps)
    lb = pd.read_csv(ROOT / "data" / "leaderboard_pitchers.csv")
    row = lb[(lb.player_id == pid) & (lb.year == 2026)].iloc[0]
    name = row["name"]
    sl = data.season_line(d, 2026)
    ip = row["p_formatted_ip"]
    gs_en = f"{sl['gs']} GS" if det["role"] == "SP" else f"{sl['g']} G"
    gs_es = f"{sl['gs']} aperturas" if det["role"] == "SP" else f"{sl['g']} juegos"
    pre = f"{record_era} · " if record_era else ""
    season_line = {"en": f"2026 ({sl['teams']}): {pre}{gs_en} · {ip} IP · {sl['k']} K · {sl['bb']} BB",
                   "es": f"2026 ({sl['teams']}): {pre}{gs_es} · {ip} IP · {sl['k']} K · {sl['bb']} BB"}
    ab = absences_2024_26(apps)
    ab_en = "none" if not ab else ", ".join(f"{a['season']} ({a['days']} days)" for a in ab)
    ab_es = "ninguna" if not ab else ", ".join(f"{a['season']} ({a['days']} días)" for a in ab)
    aav_en = f" · {aav}/yr" if aav else ""
    aav_es = f" · {aav}/año" if aav else ""
    profile_line = {"en": f"Age {int(row['player_age'])} (2026){aav_en} · In-season absences of 14+ days (2024–26): {ab_en}",
                    "es": f"{int(row['player_age'])} años (2026){aav_es} · Ausencias de 14+ días (2024–26): {ab_es}"}
    events = [dict(kind="absence", start=a["start"], end=a["end"],
                   label={"en": f"Absence\n{a['days']} days", "es": f"Ausencia\n{a['days']} días"}) for a in det["absences"]]
    events += [dict(kind="team", date=c["date"], label={"en": f"To {c['to']}", "es": f"A {c['to']}"})
               for c in det["team_changes"]]
    spec = dict(pid=int(pid), name=name, slug=slugify(name), deal={"en": deal_en, "es": deal_es},
                season_line=season_line, profile_line=profile_line, events=events, detection=det,
                rows_downloaded=info, texts={})
    an = analysis.analyze(pid, det)
    w = WORK / spec["slug"]
    w.mkdir(parents=True, exist_ok=True)
    cards.OUT.mkdir(parents=True, exist_ok=True)
    (w / "spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (w / "analysis.json").write_text(json.dumps(an, indent=1, default=str), encoding="utf-8")
    sheet = texts.facts_sheet(spec, an)
    (w / "facts.txt").write_text(sheet, encoding="utf-8")
    return dict(slug=spec["slug"], name=name, role=det["role"], split_by=det["split_by"],
                periods=[dict(key=p["key"], label=p["label"]["en"], n=p["n"], teams=p["teams"], start=p["start"], end=p["end"])
                         for p in det["periods"]],
                reference=det["periods"][det["ref"]]["label"]["en"], events=events, facts=sheet)


def load(slug):
    w = WORK / slug
    spec = json.loads((w / "spec.json").read_text(encoding="utf-8"))
    an = json.loads((w / "analysis.json").read_text(encoding="utf-8"))
    return spec, an


def save_spec(spec):
    (WORK / spec["slug"] / "spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def qa(spec, an, rendered=None) -> list[dict]:
    sheet = texts.facts_sheet(spec, an)
    allowed = texts.allowed_numbers(sheet)
    res = []

    def add(item, ok, detail=""):
        res.append(dict(item=item, status="PASS" if ok else "FAIL", detail=detail))

    add("context: contract, season line, age/absences", all([spec["deal"]["en"], spec["season_line"]["en"], spec["profile_line"]["en"]]))
    add("metrics: body + results (slide 1), stuff + approach + mix (slide 2)", True, "fixed by design")
    add("no metric repeated across slides", not set(analysis.SLIDE1) & set(analysis.SLIDE2))
    add("sample size (n) in every period header", all(p["n"] > 0 for p in an["periods"]))
    missing = [m for m, c in an["league"].items() if c["avg"] is None]
    add("league context for every league metric", not missing, ", ".join(missing))
    add("periods with 3+ appearances", all(p["n"] >= 3 for p in an["periods"][1:]))
    t = spec.get("texts", {})
    add("texts written in EN and ES", all(k in t.get(l, {}) for l in ("en", "es")
                                          for k in ("headline", "confirmed", "interpretation", "profile_note")))
    bad_nums, bad_words = [], []
    for lang in ("en", "es"):
        for k, v in t.get(lang, {}).items():
            bad_nums += [f"{lang}.{k}: {n}" for n in texts.check_numbers(v, allowed)]
            bad_words += [f"{lang}.{k}: {w}" for w in texts.check_banned(v, lang)]
    add("every number in the texts comes from the facts", not bad_nums, "; ".join(bad_nums))
    add("tone: no blame / luck / double-meaning words", not bad_words, "; ".join(bad_words))
    if t.get("en") and t.get("es"):
        ne = sorted(n for n in texts.NUM.findall(" ".join(t["en"].values())) if n not in texts.WHITELIST)
        ns = sorted(n for n in texts.NUM.findall(" ".join(t["es"].values())) if n not in texts.WHITELIST)
        add("EN and ES texts use the same numbers", ne == ns, "" if ne == ns else f"EN {ne} vs ES {ns}")
    for lang in ("en", "es"):
        h = t.get(lang, {}).get("headline", "")
        lines = h.split("\n")
        add(f"headline fits ({lang}): max 2 lines of 44 chars", len(lines) <= 2 and all(len(x) <= 44 for x in lines), h)
    if rendered:
        issues = [f"{lang}: {i}" for lang, r in rendered.items() for i in r["layout_issues"]]
        add("layout: nothing cut off or overlapping", not issues, "; ".join(issues[:6]))
    return res


def render(slug):
    spec, an = load(slug)
    out = cards.render(spec, an)
    report = qa(spec, an, out)
    (WORK / slug / "qa.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return dict(files=out, qa=report, all_pass=all(r["status"] == "PASS" for r in report))
