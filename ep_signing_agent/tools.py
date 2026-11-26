"""Tools the agent can call. Every number is computed here; the model only writes words around them."""
import json

from .core import data, pipeline, texts


def find_pitcher(name: str) -> dict:
    """Find a pitcher's MLBAM id by name in the 2024-26 Baseball Savant leaderboard.

    Args:
        name: The pitcher's name as written in the transaction, e.g. "Antonio Senzatela".
    Returns:
        Candidates with pid, name, last team, season and role. Pick the right one; ask if ambiguous.
    """
    hits = data.find_player(name)
    return {"candidates": hits, "count": len(hits)}


def prepare_card(pid: int, deal_en: str, deal_es: str, aav: str = "", record_era: str = "") -> dict:
    """Download Statcast, detect the card periods automatically and compute every number.

    Args:
        pid: MLBAM id from find_pitcher.
        deal_en: Contract line in English, e.g. "Brewers · 1 year / $4.75M · Nov 25, 2026".
        deal_es: Same line in Spanish, e.g. "Brewers · 1 año / $4.75M · 25 nov 2026".
        aav: Average annual value, e.g. "$25M" ("" if not reported).
        record_era: 2026 W-L and ERA from a reliable source, e.g. "10-11 · 4.42 ERA" ("" if unknown).
    Returns:
        slug, role, periods, reference period, events (absences / team changes) and the FACTS sheet.
        The facts sheet is the only source of numbers you may write.
    """
    return pipeline.prepare(int(pid), deal_en, deal_es, aav, record_era)


def set_labels(slug: str, labels_json: str) -> dict:
    """Rename period and event labels after you verified what happened (e.g., the absence was elbow surgery).

    Args:
        slug: Card slug from prepare_card.
        labels_json: JSON like {"periods": {"p1": {"en": "2026 pre-surgery", "es": "2026 pre-cirugía"}},
                     "events": [{"en": "IL: elbow surgery", "es": "IL: cirugía de codo"}]}.
                     Event labels follow the order of prepare_card events; keep each line under 22 characters
                     (use \\n for a second line). Never label something you did not verify in a public source.
    """
    spec, an = pipeline.load(slug)
    lab = json.loads(labels_json)
    for p in spec["detection"]["periods"] + an["periods"]:
        if p["key"] in lab.get("periods", {}):
            p["label"] = lab["periods"][p["key"]]
    for ev, new in zip(spec["events"], lab.get("events", [])):
        if new:
            ev["label"] = new
    pipeline.save_spec(spec)
    (pipeline.WORK / slug / "analysis.json").write_text(json.dumps(an, indent=1, default=str), encoding="utf-8")
    (pipeline.WORK / slug / "facts.txt").write_text(texts.facts_sheet(spec, an), encoding="utf-8")
    return {"ok": True, "facts": texts.facts_sheet(spec, an)}


def write_texts(slug: str, texts_json: str) -> dict:
    """Save the card texts and check them against the facts (numbers, tone, headline size, EN/ES parity).

    Args:
        slug: Card slug.
        texts_json: JSON {"en": {"headline", "confirmed", "interpretation", "profile_note"}, "es": {...same keys}}.
            headline: 2 lines max (use \\n), 44 characters per line max.
            confirmed: only changes marked SIGNIFICANT in the facts.
            interpretation: the biomechanical/development reading, framed as an opportunity or what to monitor.
            profile_note: slide-2 reading (spin, IVB, K%, BB%, whiff, chase, ground balls, pitch mix).
    Returns:
        problems found; fix them and call again until the list is empty.
    """
    spec, an = pipeline.load(slug)
    spec["texts"] = json.loads(texts_json)
    pipeline.save_spec(spec)
    report = [r for r in pipeline.qa(spec, an) if r["status"] == "FAIL"]
    return {"problems": report, "ok": not report}


def render_cards(slug: str) -> dict:
    """Render the 4 PNGs (slide 1 + slide 2, EN + ES) and run the full EP checklist, including layout.

    Returns:
        file paths, the checklist (PASS/FAIL per item) and all_pass. If anything fails, fix it and render again.
    """
    out = pipeline.render(slug)
    return {"files": out["files"], "checklist": out["qa"], "all_pass": out["all_pass"]}


def save_post(slug: str, post_en: str, post_es: str) -> dict:
    """Save the bilingual LinkedIn post and check it (numbers from the facts, tone, under 3,000 characters together).

    Args:
        slug: Card slug.
        post_en: Full English half.
        post_es: Full Spanish half (same content as the English half).
    """
    spec, an = pipeline.load(slug)
    allowed = texts.allowed_numbers(texts.facts_sheet(spec, an))
    full = post_en.strip() + "\n\n—\n\n" + post_es.strip()
    problems = []
    bad = texts.check_numbers(post_en, allowed) + texts.check_numbers(post_es, allowed)
    if bad:
        problems.append(f"numbers not in facts: {sorted(set(bad))}")
    words = texts.check_banned(post_en, "en") + texts.check_banned(post_es, "es")
    if words:
        problems.append(f"tone words: {words}")
    if len(full) > 3000:
        problems.append(f"too long: {len(full)} characters (max 3,000)")
    ne = sorted(n for n in texts.NUM.findall(post_en) if n not in texts.WHITELIST)
    ns = sorted(n for n in texts.NUM.findall(post_es) if n not in texts.WHITELIST)
    if ne != ns:
        problems.append("EN and ES halves do not use the same numbers")
    path = pipeline.WORK / slug / "linkedin_post.txt"
    path.write_text(full, encoding="utf-8")
    return {"problems": problems, "ok": not problems, "characters": len(full), "path": str(path)}
