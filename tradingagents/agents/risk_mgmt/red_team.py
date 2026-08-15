"""Red Team — one adversarial pass over a written thesis.

Replaces the Bull, Bear, Aggressive, Conservative, and Neutral agents: five
LLM calls whose combined job was "argue both sides". With the default single
round none of them was actually a debate — the first speaker on each side had
no counterparty and was being asked to rebut an empty string — and none could
see the portfolio, so they argued about risk in the abstract while code made
every decision that actually constrained it.

Attacking a concrete, already-written thesis is a sharper use of the call.
The draft exists, the levels are on the page, the real exposure figures are
in context, and the objection has something specific to land on.

The prompt works hard against two failure modes: manufacturing objections when
the thesis is sound, and arguing the opposite direction rather than attacking
the reasoning. A red team that always finds the trade wrong carries no
information.
"""

from __future__ import annotations

from tradingagents.agents.schemas import RedTeamCritique, render_red_team_critique
from tradingagents.agents.utils.agent_utils import (
    get_brevity_instruction,
    get_instrument_context_from_state,
    get_language_instruction,
    get_ticker_brief_from_state,
)
from tradingagents.agents.utils.structured import (
    bind_structured,
    invoke_structured_or_freetext,
)


def create_red_team(llm):
    structured_llm = bind_structured(llm, RedTeamCritique, "Red Team")

    def red_team_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        ticker_brief = get_ticker_brief_from_state(state)
        draft = state.get("draft_decision", "")
        risk_report = state.get("risk_report", "")

        reports = "\n\n".join(
            f"## {label}\n{content or '(unavailable)'}"
            for label, content in (
                ("Market / technical", state.get("market_report")),
                (
                    "Catalysts",
                    state.get("catalyst_report")
                    or state.get("news_report"),
                ),
                ("Sentiment", state.get("sentiment_report")),
            )
        )

        prompt = f"""You are the red team. A portfolio manager has written the decision below and your
job is to find what is wrong with it before the desk puts money behind it.

{instrument_context}{ticker_brief}

{risk_report}

**The draft decision under review**

{draft}

**The evidence it was built from**

{reports}

**How to attack it.**

Go after the *reasoning and the evidence*, not the direction. "I would have gone the other way" is
worthless. "The thesis rests on a guidance raise that the catalyst report dates to last quarter" is
the job. Specifically, check:

- Claims the analyst reports do not actually support, or that outrun what the data shows.
- Numbers that contradict the verified price structure in the desk context.
- A stop or target that is not survivable — inside one ATR, or on the wrong side of an obvious
  swing level.
- Risk the draft did not price: concentration, correlated exposure already on the book, thin cash,
  a stop that just tripped in this same instrument, a catalyst landing outside the holding window.
- Sizing inconsistent with the stated conviction or with the fund's caps.

**Be honest about a sound thesis.** If the draft is well-evidenced and correctly sized, return
verdict `thesis_holds`, give the strongest objection you can find even though it does not overturn
anything, and leave the adjustments empty. Manufacturing a fatal flaw where none exists corrupts
the signal exactly as much as missing a real one. A red team that condemns every trade tells the
desk nothing.

Reserve `thesis_broken` for cases where the core reasoning genuinely fails and the rating itself
should change.{get_brevity_instruction()}{get_language_instruction()}"""

        critique_md = invoke_structured_or_freetext(
            structured_llm,
            llm,
            prompt,
            render_red_team_critique,
            "Red Team",
            schema=RedTeamCritique,
        )

        return {"red_team_critique": critique_md}

    return red_team_node
