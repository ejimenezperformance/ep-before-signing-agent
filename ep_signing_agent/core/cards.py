"""Render the two-slide carousel (1080x1350) for one signing, EN or ES.
Slide 1 = the body (velo, arm angle, extension per appearance) + results. Slide 2 = stuff & approach.
No metric appears on both slides. Returns the paths and a layout report for the QA step."""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib import font_manager

from . import data
from .analysis import SLIDE1, SLIDE2

ROOT = Path(__file__).resolve().parents[1]
OUT = data.WORKDIR / "cards"
for _f in (ROOT / "assets" / "fonts").glob("*.ttf"):   # bundled Poppins (OFL) so Cloud Run renders the same
    font_manager.fontManager.addfont(str(_f))
NAVY, GOLD, OFF, INK, MUTED, RED, GREEN, OCHRE = "#0B1B33", "#D4A53A", "#F5F3EC", "#1B2433", "#6B7280", "#B5483B", "#2E7D5B", "#8A6A1E"
plt.rcParams["font.family"] = "Poppins"

L = {
    "en": dict(k1="BEFORE THE SIGNING", k2="STUFF & APPROACH", conf="CONFIRMED", interp="INTERPRETATION",
               velo="FB velo (mph)", arm="FB arm angle (°)", metric="Metric", avg="avg", lg="avg 2026", pct="2026 pctile",
               per="2026 · per appearance (dots), period average (red line)",
               rows1=["FB velo (mph)", "FB arm angle (°)", "Extension (ft)", "CSW%", "wOBA allowed (actual)", "xwOBA allowed (expected)"],
               rows2=["4-seam spin (rpm)", "4-seam IVB (in)", "K%", "BB%", "Whiff%", "Chase%", "Ground ball%"],
               note1="Bold = significant change vs. {ref} (BH-adjusted p < .05); results in red / green = worse / better. Plain = not different.",
               note2="Velo, arm angle, extension, CSW and xwOBA are on slide 1. Percentile vs. 2026 {role}s, full season. "
                     "Results: 100 = best; green ≥ 67, red ≤ 33. Physical metrics: 100 = highest value. — = no league value.",
               mix="Pitch mix by period (% of pitches)",
               src1="Data: Baseball Savant (regular season, per appearance). Tests: Welch t on per-appearance means; "
                    "Benjamini-Hochberg inside the card.",
               src2="Data: Baseball Savant (regular season). League: 2026 MLB {role}s, same definitions.",
               role={"SP": "starter", "RP": "reliever"}),
    "es": dict(k1="ANTES DE FIRMAR", k2="STUFF Y ENFOQUE", conf="CONFIRMADO", interp="INTERPRETACIÓN",
               velo="Velo recta (mph)", arm="Arm angle recta (°)", metric="Métrica", avg="promedio", lg="Prom. 2026",
               pct="Percentil 2026", per="2026 · por aparición (puntos), promedio del periodo (línea roja)",
               rows1=["Velocidad recta (mph)", "Arm angle recta (°)", "Extensión (ft)", "CSW%", "wOBA permitido (real)",
                      "xwOBA permitido (esperado)"],
               rows2=["Spin recta 4S (rpm)", "IVB recta 4S (pulg.)", "K%", "BB%", "Whiff%", "Chase%", "Rodados%"],
               note1="Negrita = cambio significativo vs. {ref} (p ajustada BH < .05); resultados en rojo / verde = peor / mejor. Normal = no distinto.",
               note2="Velocidad, arm angle, extensión, CSW y xwOBA están en la imagen 1. Percentil vs. {role}s 2026, "
                     "temporada completa. Resultados: 100 = mejor; verde ≥ 67, rojo ≤ 33. Métricas físicas: 100 = valor más alto. — = sin valor de liga.",
               mix="Mezcla de lanzamientos por periodo (% de pitcheos)",
               src1="Datos: Baseball Savant (temporada regular, por aparición). Pruebas: t de Welch sobre promedios por "
                    "aparición; Benjamini-Hochberg dentro de la tarjeta.",
               src2="Datos: Baseball Savant (temporada regular). Liga: {role}s MLB 2026, mismas definiciones.",
               role={"SP": "abridore", "RP": "relevista"}),
}
FMT = {"velo": "{:.1f}", "arm": "{:.1f}", "ext": "{:.2f}", "csw": "{:.1%}", "woba": "{:.3f}", "xwoba": "{:.3f}",
       "spin": "{:.0f}", "ivb": "{:.1f}", "k": "{:.1%}", "bb": "{:.1%}", "whiff": "{:.1%}", "chase": "{:.1%}", "gb": "{:.1%}"}
PITCH = {"en": {"FF": "4-Seam", "SI": "Sinker", "CH": "Change", "SL": "Slider", "ST": "Sweeper", "CU": "Curve",
                "KC": "Knuckle-C", "FC": "Cutter", "FS": "Splitter", "SV": "Slurve", "CS": "Slow Curve"},
         "es": {"FF": "Recta 4 costuras", "SI": "Sinker", "CH": "Cambio", "SL": "Slider", "ST": "Sweeper", "CU": "Curva",
                "KC": "Knuckle-curve", "FC": "Cutter", "FS": "Splitter", "SV": "Slurve", "CS": "Curva lenta"}}
PCOL = {"FF": NAVY, "SI": "#3E5C86", "CH": GOLD, "SL": RED, "ST": "#E08A6E", "CU": GREEN, "KC": "#6FA58A",
        "FC": "#7A6FA8", "FS": "#A89A6F", "SV": "#9DB8A8", "CS": "#9DB8A8"}


def fmt(m, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = FMT[m].format(v)
    return s.replace("0.", ".", 1) if m in ("woba", "xwoba") else s


def _header(fig, spec, lang, kicker):
    fig.add_artist(plt.Rectangle((0, 0.855), 1, 0.145, color=NAVY, transform=fig.transFigure, zorder=0))
    fig.text(0.05, 0.965, kicker + "  ·  EMERSON PERFORMANCE", color=GOLD, fontsize=15, fontweight="bold")
    fig.text(0.05, 0.915, spec["name"], color="white", fontsize=40, fontweight="bold")
    fig.text(0.05, 0.875, spec["deal"][lang], color="#C9CED8", fontsize=17)
    logo = plt.imread(ROOT / "assets" / "ep_logo.png")
    lax = fig.add_axes([0.80, 0.872, 0.16, 0.115]); lax.imshow(logo); lax.axis("off")
    fig.add_artist(plt.Rectangle((0, 0.818), 1, 0.037, color=GOLD, transform=fig.transFigure, zorder=0))


def _wrap_block(fig, x, y, label, color, txt, width=118, size=11):
    fig.text(x, y, label, fontsize=11, fontweight="bold", color=color, va="top")
    lines = textwrap.wrap(txt, width)
    fig.text(x, y - 0.02, "\n".join(lines), fontsize=size, color=INK, va="top", linespacing=1.45)
    return y - 0.024 - 0.0222 * len(lines) - 0.006


def _table(ax, cols, rows, colw, colors, fs=12, scale=1.6):
    tb = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center", colWidths=colw)
    tb.auto_set_font_size(False); tb.set_fontsize(fs); tb.scale(1, scale)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#D9D5CA")
        if r == 0:
            cell.set_facecolor(NAVY); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(10.5)
        else:
            cell.set_facecolor("white" if r % 2 else OFF)
            if c == 0:
                cell.get_text().set_ha("left"); cell._loc = "left"
            if (r, c) in colors:
                cell.get_text().set_color(colors[(r, c)]); cell.get_text().set_fontweight("bold")
    return tb


def layout_report(fig):
    """Text boxes outside the figure or overlapping each other (QA)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = [t for t in fig.texts if t.get_text().strip()]
    boxes = [(t.get_text()[:40], t.get_window_extent(r)) for t in texts]
    issues = []
    for name, b in boxes:
        if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1:
            issues.append(f"outside figure: '{name}'")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1:
                inter = (min(a.x1, b.x1) - max(a.x0, b.x0)) * (min(a.y1, b.y1) - max(a.y0, b.y0))
                if inter > 30:
                    issues.append(f"overlap: '{boxes[i][0]}' / '{boxes[j][0]}'")
    for ax in fig.axes:
        ab = ax.get_window_extent(r)
        for name, b in boxes:
            if ax.get_visible() and ax.axison and ab.x0 < b.x1 and b.x0 < ab.x1 and ab.y0 < b.y1 and b.y0 < ab.y1:
                inter = (min(ab.x1, b.x1) - max(ab.x0, b.x0)) * (min(ab.y1, b.y1) - max(ab.y0, b.y0))
                if inter > 200:
                    issues.append(f"text over chart: '{name}'")
    return issues


def slide1(spec, an, lang):
    t = L[lang]
    d = data.pitches(spec["pid"])
    apps = data.appearances(d)
    P, S, ref = an["periods"], an["summary"], an["ref"]
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100)
    fig.patch.set_facecolor(OFF)
    _header(fig, spec, lang, t["k1"])
    fig.text(0.05, 0.8365, spec["season_line"][lang], color=NAVY, fontsize=14 if len(spec["season_line"][lang]) < 75 else 12,
             fontweight="bold", va="center")
    fig.text(0.05, 0.804, spec["texts"][lang]["headline"], color=NAVY, fontsize=23, fontweight="bold", linespacing=1.05, va="top")

    a26 = apps[apps.season == 2026]
    x0, x1 = a26.game_date.min() - pd.Timedelta(days=5), a26.game_date.max() + pd.Timedelta(days=42)
    for k, (m, ylab, ypos) in enumerate([("velo", t["velo"], 0.56), ("arm", t["arm"], 0.398)]):
        ax = fig.add_axes([0.08, ypos, 0.86, 0.14]); ax.set_facecolor(OFF)
        for ev in spec["events"]:
            if ev["kind"] == "absence":
                ax.axvspan(pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"]), color=NAVY, alpha=0.08, lw=0)
                xm = pd.Timestamp(ev["start"]) + (pd.Timestamp(ev["end"]) - pd.Timestamp(ev["start"])) / 2
            else:
                ax.axvline(pd.Timestamp(ev["date"]) - pd.Timedelta(days=2), color=MUTED, ls=":", lw=1.4)
                xm = pd.Timestamp(ev["date"]) - pd.Timedelta(days=2)
            if k == 0:
                ax.text(xm, 0.97, ev["label"][lang], transform=ax.get_xaxis_transform(), ha="center", va="top",
                        fontsize=10, color=MUTED, bbox=dict(facecolor=OFF, edgecolor="none", pad=1))
        if ref == 0 and S[0][m] is not None:
            ax.axhline(S[0][m], color=GOLD, ls="--", lw=2)
            ax.text(x1 - pd.Timedelta(days=36), S[0][m], f"{P[0]['label'][lang]} {t['avg']}\n{S[0][m]:.1f}", va="center",
                    fontsize=10.5, color=OCHRE, fontweight="bold")
        for p in P[1:]:
            x = a26[(a26.game_date >= p["start"]) & (a26.game_date <= p["end"])]
            ax.plot(x.game_date, x[m], "o-", color=NAVY, ms=5 if len(x) > 30 else 6, lw=1.3)
            ax.hlines(x[m].mean(), x.game_date.min(), x.game_date.max(), color=RED, lw=3, alpha=0.85)
        ax.set_ylabel(ylab, fontsize=12, color=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=10)
        ax.set_xlim(x0, x1)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        vals = a26[m].dropna().tolist() + ([S[0][m]] if ref == 0 and S[0][m] is not None else [])
        lo, hi = min(vals), max(vals)
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.3 * (hi - lo))
    fig.text(0.08, 0.708, t["per"], fontsize=11, color=MUTED)

    cols = [t["metric"]] + [f"{p['label'][lang]} (n={p['n']})" if i else p["label"][lang] for i, p in enumerate(P)]
    colors, rows = {}, []
    sig = {(x["j"], x["m"]): x for x in an["tests"]}
    for r, (lab, m) in enumerate(zip(t["rows1"], SLIDE1), start=1):
        rows.append([lab] + [fmt(m, s[m]) for s in S])
        for j in range(ref + 1, len(P)):
            x = sig.get((j, m))
            if x and x["significant"]:   # results: red/green; physical changes: bold navy (no good/bad)
                colors[(r, j + 1)] = NAVY if not x["direction"] else (RED if x["direction"] == "worse" else GREEN)
    n = len(P)
    colw = [0.31] + [0.69 / n] * n
    _table(fig.add_axes([0.05, 0.222, 0.9, 0.145]), cols, rows, colw, colors)
    for ax in fig.axes[-1:]:
        ax.axis("off")
    fig.text(0.05, 0.207, t["note1"].format(ref=P[ref]["label"][lang]), fontsize=10, color=MUTED)
    y = _wrap_block(fig, 0.05, 0.186, t["conf"], GREEN, spec["texts"][lang]["confirmed"])
    _wrap_block(fig, 0.05, y, t["interp"], OCHRE, spec["texts"][lang]["interpretation"])
    fig.text(0.05, 0.020, t["src1"], fontsize=8.5, color=MUTED)
    fig.text(0.05, 0.005, "ejimenezperformance.github.io  ·  Emerson Jimenez", fontsize=8.5, color=MUTED)
    issues = layout_report(fig)
    path = OUT / f"{spec['slug']}_1_{lang}.png"
    fig.savefig(path, facecolor=OFF); plt.close(fig)
    return path, issues


def slide2(spec, an, lang):
    t = L[lang]
    P, S, lgc = an["periods"], an["summary"], an["league"]
    role = t["role"][an["role"]]
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100)
    fig.patch.set_facecolor(OFF)
    _header(fig, spec, lang, t["k2"])
    fig.text(0.05, 0.8365, spec["profile_line"][lang], color=NAVY, fontsize=12.5, fontweight="bold", va="center")

    lg_head = f"{an['role']} {t['lg']}" if lang == "en" else t["lg"].replace("Prom.", f"Prom. {an['role']}")
    cols = [t["metric"]] + [p["label"][lang] for p in P] + [lg_head, t["pct"]]
    rows, colors = [], {}
    for r, (lab, m) in enumerate(zip(t["rows2"], SLIDE2), start=1):
        lc = lgc.get(m, {})
        pc = lc.get("pct")
        rows.append([lab] + [fmt(m, s.get(m)) for s in S] + [fmt(m, lc.get("avg")), "—" if pc is None else str(pc)])
        c = len(P) + 2
        if pc is not None and lc.get("higher_is_better") is not None:
            colors[(r, c)] = GREEN if pc >= 67 else (RED if pc <= 33 else INK)
        elif pc is not None:
            colors[(r, c)] = MUTED
    n = len(P)
    colw = [0.27] + [0.45 / n] * n + [0.14, 0.14]
    _table(fig.add_axes([0.05, 0.585, 0.9, 0.215]), cols, rows, colw, colors, fs=12.5, scale=1.95)
    fig.axes[-1].axis("off")
    fig.text(0.05, 0.575, "\n".join(textwrap.wrap(t["note2"].format(role=role), 135)), fontsize=9.5, color=MUTED,
             va="top", linespacing=1.4)

    fig.text(0.05, 0.512, t["mix"], fontsize=14, fontweight="bold", color=NAVY)
    mixes = [s["mix"] for s in S]
    types = sorted({k for mx in mixes for k, v in mx.items() if v >= 0.02}, key=lambda k: -max(mx.get(k, 0) for mx in mixes))
    bx = fig.add_axes([0.27, 0.33, 0.68, 0.17]); bx.set_facecolor(OFF)
    for i, mx in enumerate(mixes):
        left, yy = 0, len(mixes) - 1 - i
        for k in types:
            w = mx.get(k, 0)
            bx.barh(yy, w, left=left, color=PCOL.get(k, "#999"), edgecolor=OFF, height=0.62)
            if w >= 0.07:
                bx.text(left + w / 2, yy, f"{k}\n{w:.0%}", ha="center", va="center", fontsize=10, fontweight="bold",
                        color="white" if k in ("FF", "SI", "SL", "CU", "FC") else NAVY)
            left += w
        bx.text(-0.01, yy, P[i]["label"][lang], ha="right", va="center", fontsize=11, color=INK)
    bx.set_xlim(0, 1); bx.set_ylim(-0.5, len(mixes) - 0.5); bx.axis("off")
    fig.text(0.05, 0.315, "  ·  ".join(f"{k} = {PITCH[lang].get(k, k)}" for k in types), fontsize=10, color=MUTED, va="top")
    _wrap_block(fig, 0.05, 0.27, t["interp"], OCHRE, spec["texts"][lang]["profile_note"])
    fig.text(0.05, 0.020, t["src2"].format(role=role), fontsize=8.5, color=MUTED)
    fig.text(0.05, 0.005, "ejimenezperformance.github.io  ·  Emerson Jimenez", fontsize=8.5, color=MUTED)
    issues = layout_report(fig)
    path = OUT / f"{spec['slug']}_2_{lang}.png"
    fig.savefig(path, facecolor=OFF); plt.close(fig)
    return path, issues


def render(spec, an):
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for lang in ("en", "es"):
        p1, i1 = slide1(spec, an, lang)
        p2, i2 = slide2(spec, an, lang)
        out[lang] = dict(slide1=str(p1), slide2=str(p2), layout_issues=i1 + i2)
    return out
