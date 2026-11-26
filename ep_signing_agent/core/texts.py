"""Facts sheet (every number a text may use), template texts for the no-LLM mode, and validators."""
import re

from .analysis import LOWER_IS_BETTER
from .cards import fmt

NAMES = {"en": {"velo": "fastball velo", "arm": "fastball arm angle", "ext": "extension", "csw": "CSW",
                "woba": "wOBA allowed", "xwoba": "xwOBA allowed", "spin": "four-seam spin", "ivb": "four-seam IVB",
                "k": "K%", "bb": "BB%", "whiff": "whiff%", "chase": "chase%", "gb": "ground-ball%"},
         "es": {"velo": "velocidad de la recta", "arm": "arm angle de la recta", "ext": "extensión", "csw": "CSW",
                "woba": "wOBA permitido", "xwoba": "xwOBA permitido", "spin": "spin de la recta 4S", "ivb": "IVB de la recta 4S",
                "k": "K%", "bb": "BB%", "whiff": "whiff%", "chase": "chase%", "gb": "porcentaje de rodados"}}
UNITS = {"velo": " mph", "arm": "°", "ext": " ft", "spin": " rpm", "ivb": " in"}
PCT = {"csw", "k", "bb", "whiff", "chase", "gb"}
BANNED = {"en": ["fixed", "luck", "lucky", "overpaid", "bust", "mistake", "wrong", "failed", "failure", "waste"],
          "es": ["arreglado", "arreglada", "suerte", "sobrepagado", "error", "fracaso", "falló", "fallo", "desperdicio"]}
WHITELIST = {"1", "2", "3", "4", "5", "10", "14", "80", "100", "2024", "2025", "2026", "2027", "4S"}
NUM = re.compile(r"\d+(?:\.\d+)?")


def diff_str(m, a, b):
    if a is None or b is None:
        return None
    if m in PCT:
        return f"{100 * (b - a):+.1f} pts"
    if m in ("woba", "xwoba"):
        return f"{b - a:+.3f}".replace("0.", ".", 1)
    return f"{b - a:+.{0 if m == 'spin' else (2 if m == 'ext' else 1)}f}{UNITS.get(m, '')}"


def facts_sheet(spec, an) -> str:
    """Plain-text list of every number allowed in the texts, already formatted."""
    P, S = an["periods"], an["summary"]
    lines = [f"Player: {spec['name']} · {spec['deal']['en']} · role {an['role']}",
             f"Season line: {spec['season_line']['en']}", f"Profile: {spec['profile_line']['en']}",
             "Periods: " + " | ".join(f"{p['label']['en']} (n={p['n']}, {p['start']} to {p['end']}, {p['teams']})" for p in P),
             f"Reference period: {P[an['ref']]['label']['en']}"]
    for m in ["velo", "arm", "ext", "csw", "woba", "xwoba", "spin", "ivb", "k", "bb", "whiff", "chase", "gb"]:
        lines.append(f"{m}: " + " | ".join(f"{p['label']['en']} {fmt(m, s.get(m))}" for p, s in zip(P, S)))
    for t in an["tests"]:
        lines.append(f"test {P[t['i']]['label']['en']} -> {P[t['j']]['label']['en']} {t['m']}: change "
                     f"{diff_str(t['m'], S[t['i']][t['m']], S[t['j']][t['m']])}, BH q={t['q']:.3f}, "
                     f"{'SIGNIFICANT' if t['significant'] else 'not significant'}"
                     + (f", {t['direction']}" if t["direction"] and t["significant"] else ""))
    for m, c in an["league"].items():
        lines.append(f"league 2026 {an['role']} {m}: avg {fmt(m, c['avg'])}, player 2026 {fmt(m, c['value_2026'])}, "
                     f"percentile {c['pct']}")
    types = sorted({k for s in S for k, v in s["mix"].items() if v >= 0.02})
    for p, s in zip(P, S):
        lines.append(f"mix {p['label']['en']}: " + ", ".join(f"{k} {s['mix'].get(k, 0):.0%}" for k in types))
    for ev in spec["events"]:
        lines.append(f"event: {ev['kind']} {ev.get('start', ev.get('date'))} {ev['label']['en']}")
    return "\n".join(lines)


def allowed_numbers(sheet: str) -> set:
    return set(NUM.findall(sheet)) | WHITELIST


def check_numbers(text: str, allowed: set) -> list:
    return [n for n in NUM.findall(text) if n not in allowed]


def check_banned(text: str, lang: str) -> list:
    low = text.lower()
    return [w for w in BANNED[lang] if re.search(rf"\b{re.escape(w)}\b", low)]


def _sig(an):
    return [t for t in an["tests"] if t["significant"]]


def template_texts(spec, an) -> dict:
    """Deterministic, neutral texts (used when no LLM key is set). Only significant changes are CONFIRMED."""
    P, S = an["periods"], an["summary"]
    sig = sorted(_sig(an), key=lambda t: t["q"])
    last = len(P) - 1
    out = {}
    top_all = [t for t in sig if t["j"] == last][:2] or sig[:2]
    n_parts = len(top_all)
    for lang in ("en", "es"):
        lab = NAMES[lang]
        line = ", ".join(f"{lab[t['m']]} {diff_str(t['m'], S[t['i']][t['m']], S[t['j']][t['m']])}" for t in top_all)
        if len(line) > 44:
            n_parts = 1
    for lang in ("en", "es"):
        N = NAMES[lang]
        refl = P[an["ref"]]["label"][lang]
        top = top_all[:n_parts]
        if top:
            parts = [f"{N[t['m']]} {diff_str(t['m'], S[t['i']][t['m']], S[t['j']][t['m']])}" for t in top]
            head = (f"What changed vs. {refl}:\n" if lang == "en" else f"Lo que cambió vs. {refl}:\n") + ", ".join(parts)
        else:
            head = (f"No significant change\nvs. {refl}" if lang == "en" else f"Sin cambios significativos\nvs. {refl}")
        if sig:
            bits = []
            for t in sig[:5]:
                a, b = S[t["i"]][t["m"]], S[t["j"]][t["m"]]
                bits.append(f"{P[t['j']]['label'][lang]}: {N[t['m']]} {fmt(t['m'], a)} → {fmt(t['m'], b)}"
                            .replace("→", "to" if lang == "en" else "a"))
            conf = ("Significant changes vs. " if lang == "en" else "Cambios significativos vs. ") + refl + ": " + "; ".join(bits) + "."
        else:
            conf = (f"No metric changed significantly vs. {refl} after correction." if lang == "en"
                    else f"Ninguna métrica cambió de forma significativa vs. {refl} tras la corrección.")
        phys = [t for t in sig if t["m"] in ("velo", "arm", "ext") and t["j"] == last]
        if phys:
            t = phys[0]
            interp = (f"Monitor in spring whether the {N[t['m']]} change holds ({fmt(t['m'], S[t['j']][t['m']])}"
                      f"{UNITS.get(t['m'], '')} in 2026) and how the results follow." if lang == "en" else
                      f"Vigilar en spring training si se mantiene el cambio de {N[t['m']]} ({fmt(t['m'], S[t['j']][t['m']])}"
                      f"{UNITS.get(t['m'], '')} en 2026) y cómo lo siguen los resultados.")
        else:
            interp = ("The physical profile held; monitor results with the same body." if lang == "en"
                      else "El perfil físico se mantuvo; vigilar los resultados con el mismo cuerpo.")
        lg = an["league"]
        pcs = ", ".join(f"{N[m]} {lg[m]['pct']}" for m in ("k", "bb", "whiff", "chase") if lg[m]["pct"] is not None)
        role = {"SP": {"en": "starters", "es": "abridores"}, "RP": {"en": "relievers", "es": "relevistas"}}[an["role"]][lang]
        m0, m1 = S[an["ref"]]["mix"], S[last]["mix"]
        k = max(set(m0) | set(m1), key=lambda p: abs(m1.get(p, 0) - m0.get(p, 0)))
        note = (f"2026 percentiles among {role}: {pcs}. Biggest mix change: {k} {m0.get(k, 0):.0%} to {m1.get(k, 0):.0%}."
                if lang == "en" else
                f"Percentiles 2026 entre {role}: {pcs}. Mayor cambio de mezcla: {k} {m0.get(k, 0):.0%} a {m1.get(k, 0):.0%}.")
        out[lang] = dict(headline=head, confirmed=conf, interpretation=interp, profile_note=note)
    return out
