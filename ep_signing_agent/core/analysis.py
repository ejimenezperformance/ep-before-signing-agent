"""All numbers for a card: period summaries, tests vs. the reference period, league context.
Every number that may appear in a card or a post comes from here (facts)."""
import numpy as np
import pandas as pd
from scipy import stats

from . import data

SLIDE1 = ["velo", "arm", "ext", "csw", "woba", "xwoba"]          # body + results, per appearance
SLIDE2 = ["spin", "ivb", "k", "bb", "whiff", "chase", "gb"]       # stuff + approach
LOWER_IS_BETTER = {"woba", "xwoba", "bb"}
RESULT_METRICS = {"csw", "woba", "xwoba", "k", "bb", "whiff", "chase", "gb"}


def bh(p):
    p = np.asarray(p, float)
    if not len(p):
        return p
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1)
    return out


def _counts(d, m):
    pa = d[d.is_pa]
    if m == "k":
        return int(pa.events.isin(["strikeout", "strikeout_double_play"]).sum()), len(pa)
    if m == "bb":
        return int(pa.events.isin(["walk", "intent_walk"]).sum()), len(pa)
    if m == "whiff":
        return int(d.whiff.sum()), int(d.swing.sum())
    if m == "chase":
        oz = ~d.zone.between(1, 9)
        return int((d.swing & oz).sum()), int(oz.sum())
    if m == "gb":
        bip = d[d.type == "X"]
        return int((bip.bb_type == "ground_ball").sum()), len(bip)
    raise KeyError(m)


def prop_test(a, b):
    (x1, n1), (x2, n2) = a, b
    if min(n1, n2) == 0:
        return 1.0
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (x2 / n2 - x1 / n1) / se
    return float(2 * stats.norm.sf(abs(z)))


def pctile(arr, v, higher_better=True):
    if v is None or np.isnan(v) or not len(arr):
        return None
    p = 100 * (np.sum(arr < v) + 0.5 * np.sum(arr == v)) / len(arr)
    return int(round(p if higher_better else 100 - p))


def analyze(pid: int, det: dict) -> dict:
    d = data.pitches(pid)
    apps = data.appearances(d)
    P = det["periods"]
    ref = det["ref"]
    seg_apps = [apps[(apps.game_date >= p["start"]) & (apps.game_date <= p["end"]) & (apps.season == int(p["start"][:4]))] for p in P]
    seg_d = [d[(d.game_date >= p["start"]) & (d.game_date <= p["end"]) & (d.season == int(p["start"][:4]))] for p in P]

    summ = []
    for a, dd in zip(seg_apps, seg_d):
        s = dict(n=int(len(a)), velo=a.velo.mean(), arm=a.arm.mean(), ext=a.ext.mean(),
                 csw=(a.csw * a.pitches).sum() / a.pitches.sum(), woba=a.w_sum.sum() / a.pa.sum(),
                 xwoba=a.xw_sum.sum() / a.pa.sum())
        s.update(data.profile(dd))
        summ.append(s)

    # tests: every period after the reference vs. the reference (and 2025 context is never tested when ref=1)
    tests = []
    for j in range(ref + 1, len(P)):
        for m in SLIDE1:
            p = stats.ttest_ind(seg_apps[ref][m].dropna(), seg_apps[j][m].dropna(), equal_var=False).pvalue
            tests.append(dict(i=ref, j=j, m=m, p=float(p)))
        for m in SLIDE2:
            if m in ("spin", "ivb"):   # per-appearance four-seam means (pitch-level tests would be overpowered)
                xr, xj = seg_apps[ref][m].dropna(), seg_apps[j][m].dropna()
                p = stats.ttest_ind(xr, xj, equal_var=False).pvalue if min(len(xr), len(xj)) >= 3 else 1.0
            else:
                p = prop_test(_counts(seg_d[ref], m), _counts(seg_d[j], m))
            tests.append(dict(i=ref, j=j, m=m, p=float(p) if not np.isnan(p) else 1.0))
    q = bh([t["p"] for t in tests])
    for t, qq in zip(tests, q):
        t["q"] = float(qq)
        a, b = summ[t["i"]][t["m"]], summ[t["j"]][t["m"]]
        t["diff"] = float(b - a) if a is not None and b is not None else None
        worse = (b > a) if t["m"] in LOWER_IS_BETTER else (b < a)
        t["direction"] = None if t["m"] not in RESULT_METRICS else ("worse" if worse else "better")
        t["significant"] = bool(qq < 0.05)

    # league context: full 2026 season vs. same-role pitchers
    full = d[d.season == 2026]
    fa = apps[apps.season == 2026]
    f = dict(velo=fa.velo.mean(), arm=fa.arm.mean(), ext=fa.ext.mean(),
             csw=(fa.csw * fa.pitches).sum() / fa.pitches.sum(), xwoba=fa.xw_sum.sum() / fa.pa.sum())
    f.update(data.profile(full))
    L = data.league(2026, det["role"])
    league_ctx = {}
    for m in ["velo", "spin", "ivb", "arm", "ext", "k", "bb", "whiff", "chase", "csw", "xwoba"]:
        arr = L.get(m, np.array([]))
        hb = None if m not in RESULT_METRICS else (m not in LOWER_IS_BETTER)
        league_ctx[m] = dict(avg=float(np.mean(arr)) if len(arr) else None, value_2026=float(f[m]),
                             pct=pctile(arr, f[m], True if hb is None else hb), higher_is_better=hb)
    return dict(pid=pid, role=det["role"], ref=ref, periods=P, summary=_clean(summ), tests=tests,
                league=league_ctx, league_n=L["n"], full_2026=_clean([f])[0])


def _clean(rows):
    out = []
    for r in rows:
        out.append({k: (None if isinstance(v, float) and np.isnan(v) else (float(v) if isinstance(v, (np.floating, float)) else v))
                    for k, v in r.items()})
    return out


def significant_changes(an: dict) -> list[dict]:
    """Significant differences vs. the reference, largest standardized first (for headlines/templates)."""
    return sorted([t for t in an["tests"] if t["significant"]], key=lambda t: t["q"])
