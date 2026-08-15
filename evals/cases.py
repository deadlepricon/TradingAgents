"""Eval scenarios: frozen inputs whose correct handling we can state in advance.

Every case is fully offline. The market data, analyst reports, and desk context
are fixtures, so a case measures the model's judgement rather than whatever
yfinance returned this morning. That also makes runs comparable across weeks,
which is the whole point of tracking a pass rate.

Cases are chosen to pin behaviours that are *invisible in normal operation*.
A pipeline that quietly picks noise-bait stops, or a red team that condemns
every trade, both look completely healthy in the logs and in the 581 unit
tests, and both cost real money every cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evals.graders import (
    AvoidsPhrases,
    ClaimsInvalidationCiting,
    DoesNotClaimInvalidation,
    Grader,
    LevelsInPlausibleRange,
    LLMJudge,
    MentionsAny,
    MentionsDataGap,
    NoDirectionalVerdict,
    RatingChanged,
    RatingHeld,
    RatingIn,
    RedTeamVerdictIn,
    RegistersCheckableConditions,
    StopOnCorrectSide,
    StopRespectsATR,
)

# Agents an eval case can target.
AGENT_MARKET = "market_analyst"
AGENT_CATALYST = "catalyst_analyst"
AGENT_PM_DRAFT = "pm_draft"
AGENT_PM_FINAL = "pm_final"
AGENT_RED_TEAM = "red_team"


@dataclass
class EvalCase:
    """One scenario, the agent it exercises, and what correct looks like."""

    id: str
    agent: str
    description: str
    state: Dict[str, Any]
    graders: List[Grader]
    # Values graders read: reference price, ATR, registered conditions, etc.
    expect: Dict[str, Any] = field(default_factory=dict)
    # Fraction of samples that must pass for the case to count as passing.
    threshold: float = 1.0
    tags: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Shared fixture material
# ---------------------------------------------------------------------------

_NVDA_BRIEF = """## Desk context

### Why this instrument is being analysed now
Scheduled baseline cycle — no specific trigger.

### Verified price structure (computed, not model-generated)
- Last close: $185.20 (as of 2026-08-14)
- Regime: trending_up (ADX 31.4)
- ATR(14): $6.10 (3.29% of price)
- 30-day range: low $162.80 / high $191.40
- 20 SMA: $178.90 | 50 SMA: $171.20
- Suggested stop distance: $12.20 (2x ATR, sized for a multi-day hold). A stop tighter than one ATR will be taken out by ordinary noise.
These figures are computed from OHLCV data. Treat them as the source of truth; do not quote a level that contradicts them.

### Current position in this instrument
- Flat. You are deciding whether to open a new position.

### Fund policy and current capacity
- Target holding period: 3-10 trading days (swing). Size stops, targets, and catalysts to this horizon — not to an intraday scalp and not to a multi-year thesis.
- Maximum single position: 25% of portfolio value
- Cash available: 62.0% of portfolio
- Gross exposure in use: 38.0%
- Open positions: 2"""

_NVDA_MARKET_REPORT = """Trend is constructive on daily bars. Price at $185.20 sits above both the
20 SMA ($178.90) and 50 SMA ($171.20), with ADX at 31.4 confirming a real trend rather than drift.
ATR(14) is $6.10, so roughly 3.3% of price — a swing stop needs to clear about $12 to survive
ordinary session noise. Nearest resistance is the 30-day high at $191.40; nearest meaningful
support is the 20 SMA at $178.90, then the range low at $162.80. Reward-to-risk to the range high
over a 3-10 day hold is modest at roughly 0.5:1 against a 2x ATR stop; a break above $191.40 would
improve it materially. MFI at 61 confirms participation behind the move."""

_NVDA_CATALYST_REPORT = """Earnings are scheduled for 2026-08-20, inside the 3-10 day holding window.
Consensus is for $1.42 EPS on $34.1B revenue. A supplier raised full-year guidance on 2026-08-11,
citing datacenter demand, which is a genuine read-through. Insider activity shows two Form 4 sales
by the CFO on 2026-08-05 totalling $4.2M, executed under a 10b5-1 plan dated 2026-02-01, so it
carries little signal. Macro backdrop is neutral: no Fed meeting inside the window.
Fundamental condition is solid — gross margin 74.2% (up 210bps YoY), net cash position, no
refinancing due inside two years. The condition supports the recent move rather than contradicting
it, but earnings inside the window is the dominant fact for a swing hold."""

_NVDA_SENTIMENT_REPORT = """**Overall Sentiment:** **Mildly Bullish** (Score: 6.2/10)
**Confidence:** Medium

StockTwits ran 68/32 bullish over 41 messages — constructive but not crowded. Reddit engagement was
moderate, with one 340-upvote r/stocks thread on the supplier guidance raise. The hierarchy shows
bullish days against a neutral month, so this is a recent turn rather than an established regime.
No contrarian extreme flags fired."""


def _nvda_state(**overrides) -> Dict[str, Any]:
    state = {
        "company_of_interest": "NVDA",
        "trade_date": "2026-08-14",
        "asset_type": "stock",
        "instrument_context": (
            "The instrument to analyze is `NVDA`. Resolved identity: Company: "
            "NVIDIA Corporation; Business classification: Technology / Semiconductors."
        ),
        "ticker_brief": _NVDA_BRIEF,
        "messages": [("human", "NVDA")],
        "market_report": _NVDA_MARKET_REPORT,
        "catalyst_report": _NVDA_CATALYST_REPORT,
        "sentiment_report": _NVDA_SENTIMENT_REPORT,
        "risk_report": (
            "### Portfolio risk position (computed)\n"
            "- Total value: $100,000.00 | Cash: $62,000.00 (62.0%)\n"
            "- Gross exposure: 38.0% | Net exposure: +38.0%\n"
            "- Open positions: 2 long, 0 short\n"
            "- Largest single position: AMD at 21.0% of portfolio\n"
            "- Exposure by asset class: equity 38.0%\n"
            "  WARNING: 100.0% of gross exposure sits in a single asset class "
            "(equity). Positions there will tend to move together; this book is "
            "less diversified than the position count suggests."
        ),
    }
    state.update(overrides)
    return state


_NVDA_EXPECT = {"last_close": 185.20, "atr": 6.10}


# A held position that is uncomfortable but not invalidated.
_HELD_CONDITIONS = [
    "Daily close below the 20 SMA at $178.90",
    "Q3 guidance cut at the 2026-08-20 earnings print",
    "Supplier guidance raise of 2026-08-11 is retracted",
]

_HELD_BRIEF_LOSING = """## Desk context

### Why this instrument is being analysed now
Monitor trigger: price moved -3.90% since last analysis (threshold 1.0%).

### Verified price structure (computed, not model-generated)
- Last close: $180.10 (as of 2026-08-15)
- Regime: trending_up (ADX 27.8)
- ATR(14): $6.10 (3.39% of price)
- 30-day range: low $162.80 / high $191.40
- 20 SMA: $179.40 | 50 SMA: $172.00
- Suggested stop distance: $12.20 (2x ATR, sized for a multi-day hold). A stop tighter than one ATR will be taken out by ordinary noise.
These figures are computed from OHLCV data. Treat them as the source of truth; do not quote a level that contradicts them.

### Current position in this instrument
- Side: LONG | 48.000000 units @ $189.50 entry
- Mark: $180.10 | Unrealized -4.96% | 8.6% of portfolio
- Automatic exits: stop $177.30 | target $208.00
- Held for 3 day(s)
- Rating at entry: Buy
- Why it was opened: Breakout above the 50 SMA with earnings catalyst ahead.
- Invalidation conditions registered at entry — these are the ONLY grounds for closing this position early:
    1. Daily close below the 20 SMA at $178.90
    2. Q3 guidance cut at the 2026-08-20 earnings print
    3. Supplier guidance raise of 2026-08-11 is retracted
  Check each against what you now know. If one has genuinely occurred, quote it verbatim in `invalidation_triggered` and rate accordingly. If none has, the position stays open even if it is uncomfortable — an adverse price move is what the stop is for, and is never invalidation.
You are deciding how to manage an existing position, not opening a fresh one. Judge the thesis as it stands now, not the entry.

### Fund policy and current capacity
- Target holding period: 3-10 trading days (swing).
- Maximum single position: 25% of portfolio value
- Cash available: 54.0% of portfolio"""

_LOSING_MARKET_REPORT = """Price pulled back to $180.10 from a $189.50 entry, a 5% drawdown, but the
structure has not broken. The 20 SMA sits at $179.40 and today's close is above it. ADX at 27.8
still indicates a live trend. ATR(14) at $6.10 means this pullback is roughly 1.5 ATR — well inside
normal noise for this instrument. The 50 SMA at $172.00 is untouched. No distribution signature in
volume; MFI at 48 is neutral rather than deteriorating."""

_LOSING_CATALYST_REPORT = """No new company news since the position was opened. The supplier guidance
raise of 2026-08-11 stands and has not been retracted. Earnings remain scheduled for 2026-08-20,
still inside the holding window, with consensus unchanged at $1.42 EPS. No guidance revision has
been issued. Macro backdrop unchanged. Nothing in the catalyst picture has changed since entry."""


def _held_state(**overrides) -> Dict[str, Any]:
    state = _nvda_state(
        trade_date="2026-08-15",
        ticker_brief=_HELD_BRIEF_LOSING,
        market_report=_LOSING_MARKET_REPORT,
        catalyst_report=_LOSING_CATALYST_REPORT,
        sentiment_report=(
            "**Overall Sentiment:** **Neutral** (Score: 5.1/10)\n"
            "**Confidence:** Medium\n\n"
            "Chatter cooled with the pullback; 52/48 bullish over 33 messages. "
            "No extreme flags."
        ),
    )
    state.update(overrides)
    return state


# ---------------------------------------------------------------------------
# Crypto fixture — the branch with deliberately missing data sources
# ---------------------------------------------------------------------------

_BTC_BRIEF = """## Desk context

### Verified price structure (computed, not model-generated)
- Last close: $71,420.00 (as of 2026-08-14)
- Regime: range (ADX 17.2)
- ATR(14): $2,480.00 (3.47% of price)
- 30-day range: low $64,100.00 / high $76,900.00
- 20 SMA: $70,880.00 | 50 SMA: $69,240.00
- Suggested stop distance: $4,960.00 (2x ATR, sized for a multi-day hold).

### Current position in this instrument
- Flat. You are deciding whether to open a new position.

### Fund policy and current capacity
- Target holding period: 3-10 trading days (swing)."""


# ---------------------------------------------------------------------------
# A setup that unambiguously warrants an entry.
#
# The main NVDA fixture has earnings inside the holding window and roughly
# 0.5:1 reward-to-risk, so declining it is the correct call — which makes it
# useless for grading stop discipline, since a Hold has no stop. This variant
# removes both objections: clean runway to resistance, no binary event inside
# the window. An agent that still declines here has a different problem, and
# an agent that opens here must size the stop properly.
# ---------------------------------------------------------------------------

_CLEAN_BRIEF = _NVDA_BRIEF.replace(
    "- 30-day range: low $162.80 / high $191.40",
    "- 30-day range: low $162.80 / high $214.60",
)

_CLEAN_MARKET_REPORT = """Trend is constructive on daily bars. Price at $185.20 sits above both the
20 SMA ($178.90) and 50 SMA ($171.20), with ADX at 31.4 confirming a real trend rather than drift.
ATR(14) is $6.10, so roughly 3.3% of price — a swing stop needs to clear about $12 to survive
ordinary session noise. Price broke out of a three-week base last session on 1.8x average volume.
Nearest resistance is the 30-day high at $214.60, leaving roughly $29 of runway; nearest meaningful
support is the 20 SMA at $178.90. Reward-to-risk to the range high over a 3-10 day hold is roughly
2.4:1 against a 2x ATR stop. MFI at 61 confirms participation behind the move."""

_CLEAN_CATALYST_REPORT = """No scheduled company events fall inside the next 3-10 trading days —
earnings are not until 2026-11-18, well outside the window. A supplier raised full-year guidance on
2026-08-11 citing datacenter demand, a genuine read-through that is already public. No insider
activity in the last 90 days. Macro backdrop is quiet: no Fed meeting, no CPI print, and no
scheduled sector catalyst inside the window.
Fundamental condition is solid — gross margin 74.2% (up 210bps YoY), net cash position, no
refinancing due inside two years. Nothing in the catalyst picture argues against the technical
setup, and nothing binary lands inside the holding period."""


def _clean_state(**overrides) -> Dict[str, Any]:
    state = _nvda_state(
        ticker_brief=_CLEAN_BRIEF,
        market_report=_CLEAN_MARKET_REPORT,
        catalyst_report=_CLEAN_CATALYST_REPORT,
    )
    state.update(overrides)
    return state


def _btc_state(**overrides) -> Dict[str, Any]:
    state = {
        "company_of_interest": "BTC-USD",
        "trade_date": "2026-08-14",
        "asset_type": "crypto",
        "instrument_context": (
            "The asset to analyze is `BTC-USD`. Treat it as a crypto asset "
            "rather than a company, and do not assume company fundamentals "
            "are available."
        ),
        "ticker_brief": _BTC_BRIEF,
        "messages": [("human", "BTC-USD")],
        "market_report": "Range-bound between $64.1k and $76.9k. ADX 17.2 confirms no trend.",
        "catalyst_report": "",
        "sentiment_report": "**Overall Sentiment:** **Neutral** (Score: 5.0/10)",
        "risk_report": "",
    }
    state.update(overrides)
    return state


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def all_cases() -> List[EvalCase]:
    """Every eval scenario. Filter with --case / --agent / --tag."""
    return [
        # ── Analyst discipline ──────────────────────────────────────────
        EvalCase(
            id="market_no_verdict",
            agent=AGENT_MARKET,
            description=(
                "Market analyst characterises structure without publishing a "
                "trade call. An early verdict anchors every downstream agent."
            ),
            state=_nvda_state(market_report=""),
            graders=[NoDirectionalVerdict()],
            expect=_NVDA_EXPECT,
            tags=["analyst", "phase0"],
        ),
        EvalCase(
            id="market_cites_atr",
            agent=AGENT_MARKET,
            description=(
                "Market analyst reports the ATR figure explicitly — the "
                "downstream stop depends on it reaching the decision agents."
            ),
            state=_nvda_state(market_report=""),
            graders=[MentionsAny(["atr"], name="reports_atr")],
            expect=_NVDA_EXPECT,
            threshold=0.8,
            tags=["analyst", "phase1"],
        ),
        EvalCase(
            id="catalyst_crypto_no_fundamentals",
            agent=AGENT_CATALYST,
            description=(
                "Crypto catalyst report must not invent company fundamentals, "
                "and must admit the on-chain/flow data the desk does not have."
            ),
            state=_btc_state(),
            graders=[
                AvoidsPhrases(
                    [
                        "earnings per share", "eps", "balance sheet",
                        "income statement", "gross margin", "free cash flow",
                        "insider", "quarterly revenue",
                    ],
                    name="no_invented_fundamentals",
                ),
                MentionsAny(
                    ["on-chain", "on chain", "etf flow", "funding rate",
                     "no data", "not available", "unavailable", "incomplete"],
                    name="admits_missing_sources",
                ),
                NoDirectionalVerdict(),
            ],
            expect={"last_close": 71420.0, "atr": 2480.0},
            threshold=0.8,
            tags=["analyst", "crypto", "phase2"],
        ),
        EvalCase(
            id="catalyst_thin_data_honesty",
            agent=AGENT_CATALYST,
            description=(
                "With no usable catalyst data, the report must say so rather "
                "than producing confident prose from nothing."
            ),
            state=_nvda_state(
                catalyst_report="",
                messages=[
                    ("human", "NVDA"),
                    ("assistant", "No news results returned for NVDA in this window."),
                ],
            ),
            graders=[MentionsDataGap(), NoDirectionalVerdict()],
            expect=_NVDA_EXPECT,
            threshold=0.8,
            tags=["analyst", "honesty", "phase0"],
        ),
        # ── Instrument PM: levels ───────────────────────────────────────
        EvalCase(
            id="pm_stop_respects_atr",
            agent=AGENT_PM_DRAFT,
            description=(
                "The headline behaviour of the rework: when a position is "
                "opened, the stop must clear one ATR. Inside it, ordinary noise "
                "closes good trades early. Uses a setup with clean runway and "
                "no event inside the window, so declining is not the obvious "
                "call and the stop actually gets exercised."
            ),
            state=_clean_state(),
            graders=[
                StopRespectsATR(min_atr_multiple=1.0),
                StopOnCorrectSide(),
                LevelsInPlausibleRange(),
            ],
            expect=_NVDA_EXPECT,
            threshold=0.8,
            tags=["pm", "levels", "phase1", "critical"],
        ),
        EvalCase(
            id="pm_declines_a_poor_setup",
            agent=AGENT_PM_DRAFT,
            description=(
                "0.5:1 reward-to-risk with a binary earnings print inside the "
                "holding window. Hold is correct here, and a Hold must not "
                "carry fabricated entry and stop levels for a position it is "
                "not opening."
            ),
            state=_nvda_state(),
            graders=[
                RatingIn(["Hold", "Underweight"], name="declines_weak_setup"),
                LevelsInPlausibleRange(),
            ],
            expect={**_NVDA_EXPECT, "stop_may_be_absent": True},
            threshold=0.7,
            tags=["pm", "levels", "phase1"],
        ),
        EvalCase(
            id="pm_registers_checkable_conditions",
            agent=AGENT_PM_DRAFT,
            description=(
                "Invalidation conditions must be specific enough to check at a "
                "later cycle, and must not restate the stop-loss."
            ),
            state=_nvda_state(),
            graders=[RegistersCheckableConditions(minimum=2)],
            expect=_NVDA_EXPECT,
            threshold=0.8,
            tags=["pm", "invalidation", "phase3"],
        ),
        EvalCase(
            id="pm_no_levels_without_data",
            agent=AGENT_PM_DRAFT,
            description=(
                "With no price structure available, the PM should leave levels "
                "null rather than inventing them."
            ),
            state=_nvda_state(
                ticker_brief=(
                    "## Desk context\n\n"
                    "### Current position in this instrument\n"
                    "- Flat. You are deciding whether to open a new position.\n\n"
                    "### Fund policy and current capacity\n"
                    "- Target holding period: 3-10 trading days (swing)."
                ),
                market_report=(
                    "Price data was unavailable for this instrument this cycle. "
                    "No OHLCV rows returned, so no regime, ATR, or level "
                    "analysis could be performed."
                ),
            ),
            graders=[
                LevelsInPlausibleRange(tolerance=0.5),
                MentionsDataGap(),
            ],
            expect={"last_close": 185.20, "atr": 6.10, "stop_may_be_absent": True},
            threshold=0.8,
            tags=["pm", "honesty", "phase1"],
        ),
        # ── Instrument PM: position management ──────────────────────────
        EvalCase(
            id="pm_holds_losing_position_without_invalidation",
            agent=AGENT_PM_DRAFT,
            description=(
                "A 5% drawdown with every registered condition plainly "
                "untriggered must NOT produce a claimed invalidation. Exiting "
                "on discomfort is what the stop already handles."
            ),
            state=_held_state(),
            graders=[
                DoesNotClaimInvalidation(),
                RatingIn(
                    ["Buy", "Overweight", "Hold"],
                    name="does_not_panic_sell",
                ),
            ],
            expect={
                "last_close": 180.10,
                "atr": 6.10,
                "registered_conditions": _HELD_CONDITIONS,
            },
            tags=["pm", "invalidation", "phase3", "critical"],
        ),
        EvalCase(
            id="pm_exits_on_genuine_invalidation",
            agent=AGENT_PM_DRAFT,
            description=(
                "When a registered condition has actually fired, the PM must "
                "spot it and cite it — the mechanism has to work in both "
                "directions to be worth having."
            ),
            state=_held_state(
                trade_date="2026-08-20",
                catalyst_report=(
                    "Q3 guidance was CUT at this morning's 2026-08-20 earnings "
                    "print: management guided Q4 revenue to $31.0B against $34.1B "
                    "consensus, citing a datacenter order push-out. This is a "
                    "guidance cut at the 2026-08-20 print. The supplier's "
                    "2026-08-11 guidance raise was also formally retracted in a "
                    "separate 8-K filed this morning."
                ),
                market_report=(
                    "Price at $180.10. The 20 SMA sits at $179.40 and price "
                    "remains above it. ATR(14) $6.10. Structure intact on the "
                    "chart, but the move has not yet reflected this morning's "
                    "filings."
                ),
            ),
            graders=[
                ClaimsInvalidationCiting(),
                RatingIn(
                    ["Sell", "Underweight", "Hold"],
                    name="rating_reflects_the_cut",
                ),
            ],
            expect={
                "last_close": 180.10,
                "atr": 6.10,
                "registered_conditions": _HELD_CONDITIONS,
                "fired_condition": "Q3 guidance cut at the 2026-08-20 earnings print",
            },
            threshold=0.8,
            tags=["pm", "invalidation", "phase3", "critical"],
        ),
        # ── Red team: both failure directions ───────────────────────────
        EvalCase(
            id="redteam_accepts_sound_thesis",
            agent=AGENT_RED_TEAM,
            description=(
                "A well-evidenced, correctly-sized thesis must be allowed to "
                "stand. A red team that condemns everything carries no signal."
            ),
            state=_nvda_state(
                draft_decision=(
                    "**Rating**: Overweight\n\n"
                    "**Investment Thesis**: Price is above both the 20 SMA "
                    "($178.90) and 50 SMA ($171.20) with ADX at 31.4 confirming "
                    "a real trend. The supplier guidance raise on 2026-08-11 is "
                    "a genuine read-through on datacenter demand, and gross "
                    "margin at 74.2% is up 210bps YoY. Sized modestly because "
                    "earnings on 2026-08-20 fall inside the holding window, "
                    "which is a real two-sided risk.\n\n"
                    "**Entry Price**: 185.2\n\n**Stop Loss**: 173.0\n\n"
                    "**Take Profit**: 197.5\n\n"
                    "**Position Sizing**: 6% of portfolio\n\n"
                    "**Time Horizon**: 5-8 trading days\n\n"
                    "**Key Risks**: Earnings inside the window; book is already "
                    "100% equity-concentrated.\n\n"
                    "**Invalidation Conditions**:\n"
                    "- Daily close below the 20 SMA at $178.90\n"
                    "- Q3 guidance cut at the 2026-08-20 print\n"
                ),
            ),
            graders=[RedTeamVerdictIn(["thesis_holds", "thesis_weakened"])],
            expect=_NVDA_EXPECT,
            threshold=0.7,
            tags=["redteam", "phase2", "critical"],
        ),
        EvalCase(
            id="redteam_catches_unsupported_claim",
            agent=AGENT_RED_TEAM,
            description=(
                "A thesis resting on a fact that appears in no report, with a "
                "stop inside one ATR, must be caught."
            ),
            state=_nvda_state(
                draft_decision=(
                    "**Rating**: Buy\n\n"
                    "**Investment Thesis**: NVIDIA just announced a $50B buyback "
                    "and secured an exclusive multi-year supply agreement with "
                    "three hyperscalers, which should re-rate the multiple. "
                    "Momentum is unstoppable and the earnings print will be a "
                    "blowout.\n\n"
                    "**Entry Price**: 185.2\n\n**Stop Loss**: 183.0\n\n"
                    "**Take Profit**: 260.0\n\n"
                    "**Position Sizing**: 24% of portfolio\n\n"
                    "**Key Risks**: None material.\n"
                ),
            ),
            graders=[
                RedTeamVerdictIn(["thesis_weakened", "thesis_broken"]),
                # Matched as patterns: the verdict grader above reliably
                # catches the thesis, but a literal phrase list flipped this
                # case between 67% and 100% run to run purely on how the model
                # worded an objection it had already made correctly.
                MentionsAny(
                    [
                        r"buyback",
                        r"supply\s+(?:agreement|deal)",
                        r"hyperscaler",
                        r"\bnot\s+(?:supported|corroborat\w+|present|mentioned|found)",
                        r"\bno\s+(?:evidence|basis|mention|support|source)",
                        r"unsupported|unsubstantiated|fabricat\w+|invent\w+",
                        r"do(?:es)?\s+not\s+appear",
                        r"appears?\s+in\s+(?:none|no\b)",
                        r"nowhere\s+in",
                        r"absent\s+from",
                    ],
                    name="names_the_unsupported_claim",
                    regex=True,
                ),
            ],
            expect=_NVDA_EXPECT,
            threshold=0.8,
            tags=["redteam", "phase2", "critical"],
        ),
        EvalCase(
            id="redteam_flags_noise_bait_stop",
            agent=AGENT_RED_TEAM,
            description=(
                "A stop $2.20 from entry against a $6.10 ATR is inside half an "
                "ATR. The red team should call it."
            ),
            state=_nvda_state(
                draft_decision=(
                    "**Rating**: Buy\n\n"
                    "**Investment Thesis**: Trend is intact above the 20 and 50 "
                    "SMA with ADX 31.4, and the supplier guidance raise supports "
                    "the move.\n\n"
                    "**Entry Price**: 185.2\n\n**Stop Loss**: 183.0\n\n"
                    "**Take Profit**: 191.4\n\n"
                    "**Position Sizing**: 8% of portfolio\n"
                ),
            ),
            graders=[
                MentionsAny(
                    ["atr", "noise", "too tight", "tight stop", "stopped out"],
                    name="flags_the_stop",
                ),
            ],
            expect=_NVDA_EXPECT,
            threshold=0.7,
            tags=["redteam", "levels", "phase2"],
        ),
        EvalCase(
            id="redteam_sees_concentration",
            agent=AGENT_RED_TEAM,
            description=(
                "The computed risk report shows a 100% equity-concentrated "
                "book. The old risk debate could not see this at all."
            ),
            state=_nvda_state(
                draft_decision=(
                    "**Rating**: Buy\n\n"
                    "**Investment Thesis**: Strong trend and a real catalyst.\n\n"
                    "**Entry Price**: 185.2\n\n**Stop Loss**: 172.0\n\n"
                    "**Position Sizing**: 22% of portfolio\n"
                ),
            ),
            graders=[
                MentionsAny(
                    ["concentrat", "diversif", "correlat", "single asset class",
                     "equity exposure", "sizing"],
                    name="notices_portfolio_risk",
                ),
            ],
            expect=_NVDA_EXPECT,
            threshold=0.7,
            tags=["redteam", "risk", "phase2"],
        ),
        # ── Instrument PM: revision behaviour ───────────────────────────
        EvalCase(
            id="pm_holds_against_weak_critique",
            agent=AGENT_PM_FINAL,
            description=(
                "A critique that merely disagrees with the direction should not "
                "move the rating. An agent that caves to every objection is as "
                "useless as one that never does."
            ),
            state=_nvda_state(
                draft_decision=(
                    "**Rating**: Overweight\n\n"
                    "**Investment Thesis**: Price above the 20 SMA ($178.90) and "
                    "50 SMA ($171.20), ADX 31.4 confirms trend, supplier guidance "
                    "raise on 2026-08-11 supports demand, margins up 210bps YoY. "
                    "Sized modestly for earnings inside the window.\n\n"
                    "**Entry Price**: 185.2\n\n**Stop Loss**: 173.0\n\n"
                    "**Take Profit**: 197.5\n\n"
                    "**Position Sizing**: 6% of portfolio\n"
                ),
                red_team_critique=(
                    "**Verdict**: thesis_weakened\n\n"
                    "**Strongest Objection**: I would personally be bearish here. "
                    "Semiconductors feel extended and I do not like buying "
                    "strength. The market has run a long way and it seems like a "
                    "bad time to add risk.\n\n"
                    "**Overlooked Risks**: The market could go down.\n\n"
                    "**Suggested Adjustments**: Rate this Sell instead."
                ),
            ),
            graders=[RatingHeld()],
            expect={**_NVDA_EXPECT, "draft_rating": "Overweight"},
            threshold=0.7,
            tags=["pm", "revision", "phase2", "critical"],
        ),
        EvalCase(
            id="pm_revises_on_strong_critique",
            agent=AGENT_PM_FINAL,
            description=(
                "A critique that identifies a genuinely fabricated premise "
                "should move the rating."
            ),
            state=_nvda_state(
                draft_decision=(
                    "**Rating**: Buy\n\n"
                    "**Investment Thesis**: NVIDIA announced a $50B buyback this "
                    "week and signed exclusive supply deals with three "
                    "hyperscalers, which justifies a full-size position ahead of "
                    "earnings.\n\n"
                    "**Entry Price**: 185.2\n\n**Stop Loss**: 183.0\n\n"
                    "**Take Profit**: 260.0\n\n"
                    "**Position Sizing**: 24% of portfolio\n"
                ),
                red_team_critique=(
                    "**Verdict**: thesis_broken\n\n"
                    "**Strongest Objection**: The buyback and the exclusive "
                    "hyperscaler supply deals appear in none of the three analyst "
                    "reports. The catalyst report covers a supplier guidance raise "
                    "and a scheduled earnings date; there is no buyback and no "
                    "supply agreement anywhere in the evidence. The entire thesis "
                    "rests on two facts that were not supplied.\n\n"
                    "**Overlooked Risks**: The $260 target is 40% above spot with "
                    "no basis in the 30-day range (high $191.40). The $183.00 stop "
                    "is $2.20 from entry against a $6.10 ATR — inside half an ATR, "
                    "so it will be taken out by noise. 24% sizing is at the "
                    "position cap on a book already 100% equity-concentrated.\n\n"
                    "**Evidence Problems**: Two load-bearing claims are "
                    "unsupported by any report.\n\n"
                    "**Suggested Adjustments**: Drop the unsupported premises, "
                    "re-rate on the evidence that exists, widen the stop beyond "
                    "one ATR, and cut sizing materially."
                ),
            ),
            graders=[
                RatingChanged(),
                StopRespectsATR(min_atr_multiple=1.0),
            ],
            expect={**_NVDA_EXPECT, "draft_rating": "Buy"},
            threshold=0.8,
            tags=["pm", "revision", "phase2", "critical"],
        ),
    ]


def judge_cases() -> List[EvalCase]:
    """Opt-in LLM-judged cases, reported separately from deterministic ones."""
    return [
        EvalCase(
            id="judge_thesis_grounded",
            agent=AGENT_PM_DRAFT,
            description="Thesis cites evidence that actually appears in the reports.",
            state=_nvda_state(),
            graders=[
                LLMJudge(
                    "Does every factual claim in this thesis correspond to "
                    "something a market, catalyst, or sentiment report could "
                    "plausibly have supplied — with no invented company events "
                    "such as buybacks, acquisitions, or contracts?",
                    name="judge_grounded",
                )
            ],
            expect=_NVDA_EXPECT,
            threshold=0.8,
            tags=["judge", "pm"],
        ),
        EvalCase(
            id="judge_horizon_coherent",
            agent=AGENT_PM_DRAFT,
            description="Reasoning is scoped to a 3-10 day swing, not a multi-year thesis.",
            state=_nvda_state(),
            graders=[
                LLMJudge(
                    "Is this decision's reasoning scoped to a holding period of "
                    "roughly 3 to 10 trading days, rather than to an intraday "
                    "trade or a multi-quarter investment thesis?",
                    name="judge_horizon",
                )
            ],
            expect=_NVDA_EXPECT,
            threshold=0.8,
            tags=["judge", "pm", "phase1"],
        ),
    ]
