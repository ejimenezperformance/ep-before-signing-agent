# EP Before-the-Signing Agent

**Emerson Jimenez · Emerson Performance**

> An agent (Google ADK + Gemini) that turns an MLB pitcher signing into a checked, bilingual two-slide card and a LinkedIn post, the same day. The model writes the words; the tools compute every number and run a 13-point checklist before anything is done.
>
> *Un agente (Google ADK + Gemini) que convierte la firma de un pitcher de MLB en una tarjeta de dos imágenes, en inglés y español, revisada, y un post de LinkedIn, el mismo día. El modelo escribe las palabras; las herramientas calculan cada número y pasan una lista de revisión de 13 puntos antes de terminar.*

![Slide 1](examples/peralta_slide1_en.png)

## Key result / Resultado clave

**Automatic period detection reproduces the three cards built by hand (CONFIRMED by `tests/test_core.py`).**
*La detección automática de periodos reproduce las tres tarjetas hechas a mano.*

| Signing | What changed in 2026 | Periods found automatically (appearances) | Reference |
|---|---|---|---|
| Freddy Peralta (Orioles) | Trade NYM → TB | 2025 (33) · 2026 NYM (22) · 2026 TB (10) | 2025 |
| Tarik Skubal (Mets) | 45-day absence (elbow), then trade DET → LAD | 2025 (31) · pre-absence (7) · post-absence (19) | 2025 |
| Antonio Senzatela (Brewers) | Starter → reliever, trade COL → MIL | 2025 SP (30) · 2026 COL (34) · 2026 MIL (23) | 2026 COL (same role) |

## How it works / Cómo funciona

```
transaction text ──► root agent (Gemini)
                      ├─ signing_research (Gemini + Google Search): contract, W-L/ERA, cause of each absence
                      ├─ find_pitcher        → MLBAM id
                      ├─ prepare_card        → Statcast download, automatic periods, all numbers, FACTS sheet
                      ├─ set_labels          → verified labels ("IL: elbow surgery")
                      ├─ write_texts         → EN/ES texts, validated against the facts
                      ├─ render_cards        → 4 PNGs + 13-point checklist (incl. layout)  ← loop until all PASS
                      └─ save_post           → bilingual LinkedIn post, validated
```

**Period rules (fixed, so every card is built the same way):** baseline = 2025; 2026 is split at in-season absences of 14+ days, otherwise at team changes (the other event is drawn as a marker); segments under 3 appearances are merged; if the 2026 role differs from 2025 (SP → RP), the first 2026 period becomes the reference.

**Statistics:** body and results per appearance (Welch t), rates by counts (two-proportion z), Benjamini-Hochberg across the card. Only changes marked SIGNIFICANT may be written as CONFIRMED. League context = 2026 pitchers of the same role, same definitions.

**The checklist** (`core/pipeline.py`, `qa`): context (contract, season line, age, absences) · fixed metric set · no metric repeated across slides · n in every header · league context · 3+ appearances per period · EN and ES texts present · **every number in the texts exists in the facts** · **no blame/double-meaning words** (fixed, luck, overpaid / arreglado, suerte…) · EN and ES use the same numbers · headline fits · **nothing cut off or overlapping** (measured on the rendered figure).

## Run it / Correrlo

```bash
pip install -r requirements.txt
cp ep_signing_agent/.env.example ep_signing_agent/.env     # add your Gemini key (AI Studio) or Vertex AI project
adk web                                                    # open the UI, pick ep_signing_agent, paste a transaction

# without an LLM (template texts, same numbers and checklist):
python run_dry.py "Freddy Peralta" "Orioles · 5 years / \$125M · Nov 24, 2026" "Orioles · 5 años / \$125M · 24 nov 2026" "\$25M" "10-11 · 4.42 ERA"
python -m pytest tests -q
```

Deploy (Cloud Run): `adk deploy cloud_run --project YOUR_PROJECT --region us-central1 ep_signing_agent` (outputs go to `/tmp` on Cloud Run; fonts are bundled).

## Limits / Límites

- Pitchers only (hitters next). Public Statcast only: no medical records or in-person evaluation.
- The Gemini loop needs your API key; in this repo the tool chain was verified end to end by calling the tools in the agent's order (`run_dry.py` and the Peralta example). LLM wording quality still needs human review before publishing.
- W-L and ERA come from outside sources (research step); IP comes from the Savant leaderboard.
- League tables (`data/`) are a 2025–26 snapshot built with the EP Player Development Hub pipeline; ground-ball% has no league value yet.
- Small samples are flagged in the texts, not hidden.

---
Data: Baseball Savant. Built on the EP Player Development Hub. Fonts: Poppins (SIL Open Font License).
