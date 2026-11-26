"""EP Before-the-Signing Agent (Google ADK + Gemini).

Input: a transaction ("Brewers signed free agent RHP Antonio Senzatela", or a pasted transactions page).
Output: a checked two-slide carousel (EN + ES) and a bilingual LinkedIn post for the signing.

The model never computes numbers: the tools do. The model researches context, chooses labels,
writes the words, and must pass the EP checklist before it is done.
"""
import os

from google.adk.agents import Agent
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool

from .tools import find_pitcher, prepare_card, render_cards, save_post, set_labels, write_texts

MODEL = os.environ.get("EP_MODEL", "gemini-2.5-flash")

research_agent = Agent(
    name="signing_research",
    model=MODEL,
    description="Looks up public facts about an MLB signing: contract terms, 2026 W-L and ERA, and the cause of any absence.",
    instruction=(
        "You verify facts about one MLB pitcher signing with Google Search. Return short bullet facts with the source "
        "name for each: contract (years, total, AAV, date), 2026 W-L and ERA, the cause and dates of each in-season "
        "absence you are asked about, and any trade during 2026. If a fact is not confirmed by a reliable source "
        "(MLB.com, team release, ESPN, AP, MLB Trade Rumors, The Athletic), say 'not confirmed'. Never guess."
    ),
    tools=[google_search],
)

INSTRUCTION = """
You build "Before the Signing" cards for Emerson Jimenez (Emerson Performance): one physical card per MLB
free-agent pitcher signing, published within 24 hours. You work in this order and do not skip steps.

1. Identify the signing. If the user pasted a transactions list, pick the signings of MLB free-agent PITCHERS with
   a major-league contract (skip minor-league deals, DFAs, selections, waivers) and ask which one if several.
   Hitters are not supported yet: say so.
2. find_pitcher -> pid. Then ask signing_research for: contract terms, 2026 W-L and ERA, 2026 trades.
3. prepare_card with the deal lines (EN/ES), AAV and "W-L · ERA" if confirmed. Read the FACTS sheet it returns.
4. For every event (absence, team change) ask signing_research what happened. Then call set_labels with short,
   verified labels (e.g., "IL: elbow surgery" / "IL: cirugía de codo"; periods "2026 pre-surgery" / "2026 pre-cirugía").
   If the cause is not confirmed, keep the neutral label ("Absence 45 days").
5. write_texts in English and Spanish, then render_cards. Repeat until all_pass is true (max 4 rounds).
6. save_post: one bilingual LinkedIn post (English half, then Spanish half, same content), first line = the finding.

Rules for every word you write:
- Numbers: use ONLY numbers that appear in the FACTS sheet, written the same way. Never compute new ones.
- CONFIRMED text: only changes marked SIGNIFICANT in the facts. Everything else is INTERPRETATION.
- Causality: say "came with" / "vino con", never "caused" / "causó" unless the facts show a causal design.
- Small samples: if a period has fewer than 12 appearances, say it is a small sample.
- Tone: never criticize the team or the contract. Frame it as what the club gets and the development opportunity or
  what to monitor in spring. Emerson is applying to MLB clubs; a card must read well to that club's front office.
- Words with double meaning or blame are not allowed (EN: fixed, luck, overpaid, mistake, failed; ES: arreglado,
  suerte, sobrepagado, error, fracaso). Physical changes are not good or bad by themselves; describe them.
- Spanish is natural Latin American Spanish, not a word-for-word translation. Baseball terms stay in English when
  that is how they are used (arm angle, swing-and-miss, whiff, chase, spin, IVB, xwOBA).
- Headline: 2 lines, 44 characters max per line, the one finding that matters.
- Always call him "Emerson Jimenez".
When done, reply in Spanish with: the 4 file paths, the checklist result, and the post text.
"""

root_agent = Agent(
    name="ep_before_signing_agent",
    model=MODEL,
    description="Builds checked 'Before the Signing' cards and LinkedIn posts for MLB pitcher signings.",
    instruction=INSTRUCTION,
    tools=[AgentTool(agent=research_agent), find_pitcher, prepare_card, set_labels, write_texts, render_cards, save_post],
)
