"""Pydantic schemas used by agents that produce structured output.

The framework's primary artifact is still prose: each agent's natural-language
reasoning is what users read in the saved markdown reports and what the
downstream agents read as context.  Structured output is layered onto the
three decision-making agents (Research Manager, Trader, Portfolio Manager)
so that:

- Their outputs follow consistent section headers across runs and providers
- Each provider's native structured-output mode is used (json_schema for
  OpenAI/xAI, response_schema for Gemini, tool-use for Anthropic)
- Schema field descriptions become the model's output instructions, freeing
  the prompt body to focus on context and the rating-scale guidance
- A render helper turns the parsed Pydantic instance back into the same
  markdown shape the rest of the system already consumes, so display,
  memory log, and saved reports keep working unchanged
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared rating types
# ---------------------------------------------------------------------------


class PortfolioRating(str, Enum):
    """5-tier rating used by the Research Manager and Portfolio Manager."""

    BUY = "Buy"
    OVERWEIGHT = "Overweight"
    HOLD = "Hold"
    UNDERWEIGHT = "Underweight"
    SELL = "Sell"


class TraderAction(str, Enum):
    """3-tier transaction direction used by the Trader.

    The Trader's job is to translate the Research Manager's investment plan
    into a concrete transaction proposal: should the desk execute a Buy, a
    Sell, or sit on Hold this round.  Position sizing and the nuanced
    Overweight / Underweight calls happen later at the Portfolio Manager.
    """

    BUY = "Buy"
    HOLD = "Hold"
    SELL = "Sell"


# ---------------------------------------------------------------------------
# Research Manager
# ---------------------------------------------------------------------------


class ResearchPlan(BaseModel):
    """Structured investment plan produced by the Research Manager.

    Hand-off to the Trader: the recommendation pins the directional view,
    the rationale captures which side of the bull/bear debate carried the
    argument, and the strategic actions translate that into concrete
    instructions the trader can execute against.
    """

    recommendation: PortfolioRating = Field(
        description=(
            "The investment recommendation. Exactly one of Buy / Overweight / "
            "Hold / Underweight / Sell. Reserve Hold for situations where the "
            "evidence on both sides is genuinely balanced; otherwise commit to "
            "the side with the stronger arguments."
        ),
    )
    rationale: str = Field(
        description=(
            "Conversational summary of the key points from both sides of the "
            "debate, ending with which arguments led to the recommendation. "
            "Speak naturally, as if to a teammate."
        ),
    )
    strategic_actions: str = Field(
        description=(
            "Concrete steps for the trader to implement the recommendation, "
            "including position sizing guidance consistent with the rating."
        ),
    )


def render_research_plan(plan: ResearchPlan) -> str:
    """Render a ResearchPlan to markdown for storage and the trader's prompt context."""
    return "\n".join([
        f"**Recommendation**: {plan.recommendation.value}",
        "",
        f"**Rationale**: {plan.rationale}",
        "",
        f"**Strategic Actions**: {plan.strategic_actions}",
    ])


# ---------------------------------------------------------------------------
# Trader
# ---------------------------------------------------------------------------


class TraderProposal(BaseModel):
    """Structured transaction proposal produced by the Trader.

    The trader reads the Research Manager's investment plan and the analyst
    reports, then turns them into a concrete transaction: what action to
    take, the reasoning that justifies it, and the practical levels for
    entry, stop-loss, and sizing.
    """

    action: TraderAction = Field(
        description="The transaction direction. Exactly one of Buy / Hold / Sell.",
    )
    reasoning: str = Field(
        description=(
            "The case for this action, anchored in the analysts' reports and "
            "the research plan. Two to four sentences."
        ),
    )
    entry_price: Optional[float] = Field(
        default=None,
        description="Optional entry price target in the instrument's quote currency.",
    )
    stop_loss: Optional[float] = Field(
        default=None,
        description="Optional stop-loss price in the instrument's quote currency.",
    )
    position_sizing: Optional[str] = Field(
        default=None,
        description="Optional sizing guidance, e.g. '5% of portfolio'.",
    )


def render_trader_proposal(proposal: TraderProposal) -> str:
    """Render a TraderProposal to markdown.

    The trailing ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`` line is
    preserved for backward compatibility with the analyst stop-signal text
    and any external code that greps for it.
    """
    parts = [
        f"**Action**: {proposal.action.value}",
        "",
        f"**Reasoning**: {proposal.reasoning}",
    ]
    if proposal.entry_price is not None:
        parts.extend(["", f"**Entry Price**: {proposal.entry_price}"])
    if proposal.stop_loss is not None:
        parts.extend(["", f"**Stop Loss**: {proposal.stop_loss}"])
    if proposal.position_sizing:
        parts.extend(["", f"**Position Sizing**: {proposal.position_sizing}"])
    parts.extend([
        "",
        f"FINAL TRANSACTION PROPOSAL: **{proposal.action.value.upper()}**",
    ])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Portfolio Manager
# ---------------------------------------------------------------------------


class PortfolioDecision(BaseModel):
    """Structured output produced by the Portfolio Manager.

    The model fills every field as part of its primary LLM call; no separate
    extraction pass is required. Field descriptions double as the model's
    output instructions, so the prompt body only needs to convey context and
    the rating-scale guidance.
    """

    rating: PortfolioRating = Field(
        description=(
            "The final position rating. Exactly one of Buy / Overweight / Hold / "
            "Underweight / Sell, picked based on the analysts' debate."
        ),
    )
    executive_summary: str = Field(
        description=(
            "A concise action plan covering entry strategy, position sizing, "
            "key risk levels, and time horizon. Two to four sentences."
        ),
    )
    investment_thesis: str = Field(
        description=(
            "Detailed reasoning anchored in specific evidence from the analysts' "
            "debate. If prior lessons are referenced in the prompt context, "
            "incorporate them; otherwise rely solely on the current analysis."
        ),
    )
    price_target: Optional[float] = Field(
        default=None,
        description="Optional target price in the instrument's quote currency.",
    )
    time_horizon: Optional[str] = Field(
        default=None,
        description="Optional recommended holding period, e.g. '3-6 months'.",
    )


def render_pm_decision(decision: PortfolioDecision) -> str:
    """Render a PortfolioDecision back to the markdown shape the rest of the system expects.

    Memory log, CLI display, and saved report files all read this markdown,
    so the rendered output preserves the exact section headers (``**Rating**``,
    ``**Executive Summary**``, ``**Investment Thesis**``) that downstream
    parsers and the report writers already handle.
    """
    parts = [
        f"**Rating**: {decision.rating.value}",
        "",
        f"**Executive Summary**: {decision.executive_summary}",
        "",
        f"**Investment Thesis**: {decision.investment_thesis}",
    ]
    if decision.price_target is not None:
        parts.extend(["", f"**Price Target**: {decision.price_target}"])
    if decision.time_horizon:
        parts.extend(["", f"**Time Horizon**: {decision.time_horizon}"])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Instrument Portfolio Manager
# ---------------------------------------------------------------------------


class InstrumentDecision(BaseModel):
    """The desk's complete view on one instrument, in a single call.

    Replaces the Research Manager -> Trader -> Portfolio Manager chain, which
    converted the same evidence into a rating three times in a row, each pass
    reading a lossier summary of the last. The Trader in particular received
    only the research plan, yet owned the stop level that became a live
    automatic exit.

    One agent now owns the directional call, the levels, and the risk framing,
    because they are one decision: a rating without a stop is not actionable,
    and a stop chosen by someone who cannot see the thesis is arbitrary.
    """

    rating: PortfolioRating = Field(
        description=(
            "Position rating. Exactly one of Buy / Overweight / Hold / "
            "Underweight / Sell. Commit to a side when the evidence supports "
            "one; reserve Hold for genuinely balanced evidence."
        ),
    )
    thesis: str = Field(
        description=(
            "The case for this rating, anchored in specific evidence from the "
            "analyst reports. Name the two or three facts doing the real work. "
            "If you are managing an existing position, say whether the original "
            "thesis still holds."
        ),
    )
    entry_price: Optional[float] = Field(
        default=None,
        description=(
            "Entry or add level, derived from the verified price structure. "
            "Null if the evidence does not support a specific level."
        ),
    )
    stop_loss: Optional[float] = Field(
        default=None,
        description=(
            "Stop level. Size it against ATR, not a round percentage: inside "
            "one ATR it will be taken out by noise before the thesis resolves. "
            "Null rather than fabricated when no volatility figure is available."
        ),
    )
    take_profit: Optional[float] = Field(
        default=None,
        description="Target level, ideally the next swing high/low in the direction of the trade.",
    )
    position_sizing: Optional[str] = Field(
        default=None,
        description="Sizing guidance consistent with the rating and the fund's size cap, e.g. '8% of portfolio'.",
    )
    time_horizon: Optional[str] = Field(
        default=None,
        description="Expected holding period. Keep it inside the desk's stated horizon.",
    )
    key_risks: str = Field(
        default="",
        description="The two or three things most likely to break this thesis.",
    )
    invalidation_conditions: list[str] = Field(
        default_factory=list,
        description=(
            "Two to four SPECIFIC, CHECKABLE statements that would prove this "
            "thesis wrong — the only grounds on which the desk may later close "
            "this position early. Each must be verifiable against data at a "
            "future cycle: 'daily close below the 20 SMA', 'Q3 guidance cut', "
            "'the supply agreement is not signed by 2026-09-30'. "
            "NOT vague ('thesis stops working', 'sentiment turns') and NOT a "
            "restatement of the stop-loss — price moving against the position "
            "is already handled by the stop and is never grounds for a "
            "discretionary exit. Write them so a future reader can decide "
            "yes-or-no whether each has happened."
        ),
    )
    invalidation_triggered: Optional[str] = Field(
        default=None,
        description=(
            "Only when managing an existing position: quote the specific "
            "invalidation condition registered at entry that has now actually "
            "occurred, and which therefore justifies closing early. Leave null "
            "unless one has genuinely fired. Price moving against the position "
            "is not invalidation."
        ),
    )


def render_instrument_decision(decision: InstrumentDecision) -> str:
    """Render to the ``**Rating**: X`` markdown the rest of the system parses.

    The header shape is load-bearing: ``parse_rating`` reads it, the memory log
    tags entries with it, and hedge_fund.trade_rules regexes the stop and
    target out of this text into a live PositionPlan.
    """
    parts = [
        f"**Rating**: {decision.rating.value}",
        "",
        f"**Investment Thesis**: {decision.thesis}",
    ]
    if decision.entry_price is not None:
        parts.extend(["", f"**Entry Price**: {decision.entry_price}"])
    if decision.stop_loss is not None:
        parts.extend(["", f"**Stop Loss**: {decision.stop_loss}"])
    if decision.take_profit is not None:
        parts.extend(["", f"**Take Profit**: {decision.take_profit}"])
    if decision.position_sizing:
        parts.extend(["", f"**Position Sizing**: {decision.position_sizing}"])
    if decision.time_horizon:
        parts.extend(["", f"**Time Horizon**: {decision.time_horizon}"])
    if decision.key_risks:
        parts.extend(["", f"**Key Risks**: {decision.key_risks}"])
    if decision.invalidation_conditions:
        parts.extend(["", "**Invalidation Conditions**:"])
        parts.extend(f"- {c}" for c in decision.invalidation_conditions)
    if decision.invalidation_triggered:
        parts.extend(
            ["", f"**Invalidation Triggered**: {decision.invalidation_triggered}"]
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Red Team
# ---------------------------------------------------------------------------


class RedTeamVerdict(str, Enum):
    """How badly the draft thesis survived contact with its counter-case."""

    HOLDS = "thesis_holds"
    WEAKENED = "thesis_weakened"
    BROKEN = "thesis_broken"


class RedTeamCritique(BaseModel):
    """One adversarial pass over a written thesis.

    Replaces the Bull, Bear, Aggressive, Conservative, and Neutral agents.
    Those five argued into a vacuum — with one debate round the first speaker
    on each side had no counterparty at all — and none of them could see the
    portfolio, so they debated risk in the abstract while code made every
    actual risk decision. Attacking a concrete written thesis, with real
    exposure figures in context, is a sharper use of the call.
    """

    strongest_objection: str = Field(
        description=(
            "The single best argument against the draft thesis. Attack the "
            "reasoning and the evidence, not the direction. If the strongest "
            "objection is weak, say so plainly rather than manufacturing one."
        ),
    )
    overlooked_risks: str = Field(
        description=(
            "Concrete risks the draft did not account for, including position "
            "and portfolio risk visible in the desk context (concentration, "
            "correlated exposure, cash, a stop that just tripped)."
        ),
    )
    evidence_problems: str = Field(
        default="",
        description=(
            "Claims in the draft that the analyst reports do not actually "
            "support, numbers quoted that contradict the verified price "
            "structure, or conclusions that outrun the data. Empty if none."
        ),
    )
    verdict: RedTeamVerdict = Field(
        description=(
            "thesis_holds: survives, proceed as drafted. "
            "thesis_weakened: directionally right but sizing, levels, or "
            "confidence need adjusting. "
            "thesis_broken: the core reasoning fails and the rating should change."
        ),
    )
    suggested_adjustments: str = Field(
        default="",
        description="Specific changes to rating, sizing, or levels. Empty when the thesis holds as drafted.",
    )


def render_red_team_critique(critique: RedTeamCritique) -> str:
    """Render the critique for the revision prompt and the audit log."""
    parts = [
        f"**Verdict**: {critique.verdict.value}",
        "",
        f"**Strongest Objection**: {critique.strongest_objection}",
        "",
        f"**Overlooked Risks**: {critique.overlooked_risks}",
    ]
    if critique.evidence_problems:
        parts.extend(["", f"**Evidence Problems**: {critique.evidence_problems}"])
    if critique.suggested_adjustments:
        parts.extend(["", f"**Suggested Adjustments**: {critique.suggested_adjustments}"])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Sentiment Analyst
# ---------------------------------------------------------------------------


class SentimentBand(str, Enum):
    """Discrete sentiment direction produced by the Sentiment Analyst.

    Six tiers keep the signal granular enough to be actionable while remaining
    small enough for every provider to map reliably from its JSON output.
    """

    BULLISH = "Bullish"
    MILDLY_BULLISH = "Mildly Bullish"
    NEUTRAL = "Neutral"
    MIXED = "Mixed"
    MILDLY_BEARISH = "Mildly Bearish"
    BEARISH = "Bearish"


class SentimentReport(BaseModel):
    """Structured sentiment report produced by the Sentiment Analyst.

    Replaces the previous free-form prose output so downstream consumers
    (dashboards, audit logs, PDF renderers, other agents) can read
    ``overall_band`` and ``overall_score`` without maintaining fragile regex
    fallbacks that drift with every model release. ``narrative`` preserves the
    rich source-by-source analysis; ``render_sentiment_report`` prepends a
    deterministic header so the saved report stays human-readable.
    """

    overall_band: SentimentBand = Field(
        description=(
            "Overall sentiment direction. Exactly one of: "
            "Bullish / Mildly Bullish / Neutral / Mixed / Mildly Bearish / Bearish. "
            "Use Mixed when sources point in clearly different directions. "
            "Use Neutral only when all sources are genuinely silent or non-committal."
        ),
    )
    overall_score: float = Field(
        ge=0.0,
        le=10.0,
        description=(
            "Numeric sentiment intensity on a 0–10 scale. "
            "0 = maximally bearish, 5 = neutral, 10 = maximally bullish. "
            "Guideline for consistency with overall_band: "
            "Bullish ~6.5–10, Mildly Bullish ~5.5–6.4, Neutral/Mixed ~4.5–5.5, "
            "Mildly Bearish ~3.5–4.4, Bearish ~0–3.4. "
            "Only the 0–10 bounds are enforced."
        ),
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description=(
            "Confidence in the assessment based on data quality and sample size. "
            "Use 'low' when one or more sources returned a placeholder or fewer "
            "than 5 data points; 'medium' when data is present but sparse; "
            "'high' when all three sources returned substantive data."
        ),
    )
    narrative: str = Field(
        description=(
            "Full sentiment report covering, in order: "
            "(1) source-by-source breakdown with specific evidence (cite message "
            "counts, ratios, notable posts); "
            "(2) cross-source divergences and alignments; "
            "(3) dominant narrative themes; "
            "(4) catalysts and risks surfaced by the data; "
            "(5) a markdown table summarising key sentiment signals, their "
            "direction, source, and supporting evidence."
        ),
    )


def render_sentiment_report(report: SentimentReport) -> str:
    """Render a SentimentReport to the markdown shape the rest of the system expects.

    The structured header (band + score + confidence) is prepended to the
    narrative so the saved report is both human-readable and machine-parseable
    without regex.
    """
    return "\n".join([
        f"**Overall Sentiment:** **{report.overall_band.value}** "
        f"(Score: {report.overall_score:.1f}/10)",
        f"**Confidence:** {report.confidence.capitalize()}",
        "",
        report.narrative,
    ])
