"""The shared context contract handed to every agent in a run.

Before this existed, context reached agents by accident of which node happened
to read which state key, and several things the desk plainly knew never
reached any agent at all:

* **What the fund owns.** No agent in the graph could see the portfolio, so
  the portfolio manager would rate a position "Buy" that was already at the
  size cap, and only the fund-level manager ever found out.
* **Why we are looking at this now.** The monitor knows it woke up because
  volume spiked 3x or price moved -2.1%; that reason was logged, displayed,
  and then dropped.
* **That we just got stopped out.** A ticker force-exited ten minutes ago was
  re-analysed with no knowledge of it. Only a code-level re-entry block stood
  between that and an immediate re-buy.
* **What we learned last time.** ``past_context`` — outcome-grounded
  reflections on prior decisions — reached exactly one of eleven agents.
* **The actual price structure.** ATR and support/resistance existed only as
  prose inside the market report, so the agent that sets stop levels was
  working from a number quoted through someone else's summary, if at all.

``TickerBrief`` collects all of it in one place, renders to a markdown block,
and is injected into every agent prompt. It lives here rather than in
``hedge_fund`` so the graph never imports the trading layer: the hedge fund
builds a brief and passes it down, and the CLI path passes a sparser one.

Every field is optional. ``render()`` omits sections it has no data for, so a
bare programmatic run degrades to roughly what agents saw before instead of
emitting headers over empty content.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional

Side = Literal["long", "short"]


def _money(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    if abs(value) >= 1000:
        return f"${value:,.2f}"
    if abs(value) >= 1:
        return f"${value:.2f}"
    return f"${value:.4f}"


@dataclass
class MarketSnapshot:
    """Deterministic price structure, computed not model-generated.

    Built by ``tradingagents.dataflows.market_data_validator.compute_market_snapshot``
    so that every agent quoting a level quotes the same computed number.
    """

    last_close: Optional[float] = None
    atr_14: Optional[float] = None
    atr_pct: Optional[float] = None
    adx: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    regime: str = "unclear"
    support: Optional[float] = None
    resistance: Optional[float] = None
    suggested_stop_distance: Optional[float] = None
    lookback_days: Optional[int] = None
    as_of: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "MarketSnapshot":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def render(self) -> str:
        if self.last_close is None:
            return ""
        lines = [
            "### Verified price structure (computed, not model-generated)",
            f"- Last close: {_money(self.last_close)}"
            + (f" (as of {self.as_of})" if self.as_of else ""),
            f"- Regime: {self.regime}"
            + (f" (ADX {self.adx:.1f})" if self.adx is not None else ""),
        ]
        if self.atr_14 is not None:
            atr_line = f"- ATR(14): {_money(self.atr_14)}"
            if self.atr_pct is not None:
                atr_line += f" ({self.atr_pct:.2f}% of price)"
            lines.append(atr_line)
        if self.support is not None and self.resistance is not None:
            lines.append(
                f"- {self.lookback_days or 30}-day range: "
                f"low {_money(self.support)} / high {_money(self.resistance)}"
            )
        if self.sma_20 is not None:
            sma_line = f"- 20 SMA: {_money(self.sma_20)}"
            if self.sma_50 is not None:
                sma_line += f" | 50 SMA: {_money(self.sma_50)}"
            lines.append(sma_line)
        if self.suggested_stop_distance is not None:
            lines.append(
                f"- Suggested stop distance: {_money(self.suggested_stop_distance)} "
                f"(2x ATR, sized for a multi-day hold). A stop tighter than one "
                f"ATR will be taken out by ordinary noise."
            )
        lines.append(
            "These figures are computed from OHLCV data. Treat them as the "
            "source of truth; do not quote a level that contradicts them."
        )
        return "\n".join(lines)


@dataclass
class PositionState:
    """What the fund currently holds in this instrument."""

    side: Side
    shares: float
    entry_price: float
    current_price: Optional[float] = None
    unrealized_pct: Optional[float] = None
    pct_of_portfolio: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    days_held: Optional[int] = None
    entry_reason: str = ""
    rating_at_entry: str = ""
    invalidation_conditions: List[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            "### Current position in this instrument",
            f"- Side: {self.side.upper()} | {self.shares:.6f} units "
            f"@ {_money(self.entry_price)} entry",
        ]
        if self.current_price is not None:
            line = f"- Mark: {_money(self.current_price)}"
            if self.unrealized_pct is not None:
                line += f" | Unrealized {self.unrealized_pct:+.2f}%"
            if self.pct_of_portfolio is not None:
                line += f" | {self.pct_of_portfolio:.1f}% of portfolio"
            lines.append(line)
        if self.stop_loss is not None and self.take_profit is not None:
            lines.append(
                f"- Automatic exits: stop {_money(self.stop_loss)} | "
                f"target {_money(self.take_profit)}"
            )
        if self.days_held is not None:
            lines.append(f"- Held for {self.days_held} day(s)")
        if self.rating_at_entry:
            lines.append(f"- Rating at entry: {self.rating_at_entry}")
        if self.entry_reason:
            lines.append(f"- Why it was opened: {self.entry_reason}")
        if self.invalidation_conditions:
            lines.append(
                "- Invalidation conditions registered at entry — these are the "
                "ONLY grounds for closing this position early:"
            )
            lines.extend(f"    {i + 1}. {c}" for i, c in enumerate(self.invalidation_conditions))
            lines.append(
                "  Check each against what you now know. If one has genuinely "
                "occurred, quote it verbatim in `invalidation_triggered` and "
                "rate accordingly. If none has, the position stays open even if "
                "it is uncomfortable — an adverse price move is what the stop "
                "is for, and is never invalidation."
            )
        else:
            lines.append(
                "- No invalidation conditions were registered at entry, so this "
                "position can only be closed by its stop or target."
            )
        lines.append(
            "You are deciding how to manage an existing position, not opening "
            "a fresh one. Judge the thesis as it stands now, not the entry."
        )
        return "\n".join(lines)


@dataclass
class FundPolicy:
    """The desk's standing constraints, so agents stop proposing the impossible."""

    holding_horizon: str = ""
    max_position_pct: Optional[float] = None
    cash_pct: Optional[float] = None
    gross_exposure_pct: Optional[float] = None
    open_position_count: Optional[int] = None

    def render(self) -> str:
        if not any([
            self.holding_horizon, self.max_position_pct,
            self.cash_pct, self.gross_exposure_pct,
        ]):
            return ""
        lines = ["### Fund policy and current capacity"]
        if self.holding_horizon:
            lines.append(
                f"- Target holding period: {self.holding_horizon}. Size stops, "
                f"targets, and catalysts to this horizon — not to an intraday "
                f"scalp and not to a multi-year thesis."
            )
        if self.max_position_pct is not None:
            lines.append(
                f"- Maximum single position: {self.max_position_pct:.0f}% of "
                f"portfolio value"
            )
        if self.cash_pct is not None:
            lines.append(f"- Cash available: {self.cash_pct:.1f}% of portfolio")
        if self.gross_exposure_pct is not None:
            lines.append(f"- Gross exposure in use: {self.gross_exposure_pct:.1f}%")
        if self.open_position_count is not None:
            lines.append(f"- Open positions: {self.open_position_count}")
        return "\n".join(lines)


@dataclass
class TickerBrief:
    """Everything the desk knows about this instrument, at this moment."""

    ticker: str
    trade_date: str
    instrument_context: str = ""
    cycle_reason: str = ""
    snapshot: Optional[MarketSnapshot] = None
    position: Optional[PositionState] = None
    policy: Optional[FundPolicy] = None
    recent_exits: List[str] = field(default_factory=list)
    past_context: str = ""

    def render(self) -> str:
        """Render to the markdown block injected into every agent prompt."""
        sections: List[str] = []

        if self.cycle_reason:
            sections.append(
                "### Why this instrument is being analysed now\n"
                f"{self.cycle_reason}"
            )

        if self.snapshot is not None:
            block = self.snapshot.render()
            if block:
                sections.append(block)

        if self.position is not None:
            sections.append(self.position.render())
        elif self.policy is not None:
            sections.append(
                "### Current position in this instrument\n"
                "- Flat. You are deciding whether to open a new position."
            )

        if self.recent_exits:
            sections.append(
                "### Recent automatic exits in this instrument\n"
                + "\n".join(f"- {line}" for line in self.recent_exits)
                + "\nA stop or target fired recently. Re-entering immediately "
                "into the same setup that just failed needs a specific reason, "
                "not just a still-favourable rating."
            )

        if self.policy is not None:
            block = self.policy.render()
            if block:
                sections.append(block)

        if self.past_context:
            sections.append(
                "### Prior decisions in this book and how they turned out\n"
                f"{self.past_context}\n"
                "These are your own past calls with realised outcomes attached. "
                "Where a prior reflection names a repeated mistake, do not "
                "repeat it."
            )

        if not sections:
            return ""
        return "## Desk context\n\n" + "\n\n".join(sections)
