"""Position trade rules — stop-loss, take-profit, and entry metadata.

Every open position carries a ``PositionPlan`` recording why it was opened and
the price levels that govern automatic exits.  The hedge fund manager cannot
discretionary sell/cover protected positions; only ``Portfolio.enforce_exits``
may close them when stop or take-profit levels are hit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Literal, Optional

from backtest.scoring import parse_price_target, parse_stop_loss

from hedge_fund.config import (
    DEFAULT_LONG_STOP_LOSS_PCT,
    DEFAULT_LONG_TAKE_PROFIT_PCT,
    DEFAULT_SHORT_STOP_LOSS_PCT,
    DEFAULT_SHORT_TAKE_PROFIT_PCT,
)

Side = Literal["long", "short"]

_TAKE_PROFIT_RE = re.compile(
    r"(?:take[\-\s]*profit|target).*?[\$:]?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _parse_take_profit(text: str) -> Optional[float]:
    """Extract take-profit / target price from agent markdown."""
    tp = parse_price_target(text)
    if tp is not None:
        return tp
    match = _TAKE_PROFIT_RE.search(text or "")
    if match:
        try:
            return float(match.group(1).replace(",", ""))
        except ValueError:
            pass
    return None


@dataclass
class PositionPlan:
    """Rules attached to an open position at entry time."""

    entry_reason: str
    rules: str
    stop_loss: float
    take_profit: float
    rating_at_entry: str
    opened_at: str
    entry_price: float
    side: Side

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PositionPlan":
        return cls(
            entry_reason=data.get("entry_reason", ""),
            rules=data.get("rules", ""),
            stop_loss=float(data["stop_loss"]),
            take_profit=float(data["take_profit"]),
            rating_at_entry=data.get("rating_at_entry", "Hold"),
            opened_at=data.get("opened_at", ""),
            entry_price=float(data.get("entry_price", 0)),
            side=data.get("side", "long"),
        )

    def summary(self) -> str:
        """One-line summary for logs and manager prompts."""
        return (
            f"{self.side.upper()} from ${self.entry_price:,.2f} | "
            f"SL ${self.stop_loss:,.2f} | TP ${self.take_profit:,.2f} | "
            f"rating {self.rating_at_entry}"
        )


@dataclass(frozen=True)
class ForcedExit:
    """A position closed automatically because a rule level was hit."""

    ticker: str
    side: Side
    action: Literal["sell", "cover"]
    price: float
    reason: Literal["stop_loss", "take_profit"]
    plan: PositionPlan


def _default_levels(entry_price: float, side: Side) -> tuple[float, float]:
    if side == "long":
        stop = entry_price * (1 - DEFAULT_LONG_STOP_LOSS_PCT / 100)
        tp = entry_price * (1 + DEFAULT_LONG_TAKE_PROFIT_PCT / 100)
    else:
        stop = entry_price * (1 + DEFAULT_SHORT_STOP_LOSS_PCT / 100)
        tp = entry_price * (1 - DEFAULT_SHORT_TAKE_PROFIT_PCT / 100)
    return stop, tp


def _coerce_long_levels(
    entry_price: float,
    stop_loss: Optional[float],
    take_profit: Optional[float],
) -> tuple[float, float]:
    default_stop, default_tp = _default_levels(entry_price, "long")
    stop = stop_loss if stop_loss and stop_loss < entry_price else default_stop
    tp = take_profit if take_profit and take_profit > entry_price else default_tp
    return stop, tp


def _coerce_short_levels(
    entry_price: float,
    stop_loss: Optional[float],
    take_profit: Optional[float],
) -> tuple[float, float]:
    default_stop, default_tp = _default_levels(entry_price, "short")
    # Short stop = price rising (above entry); TP = price falling (below entry)
    stop = stop_loss if stop_loss and stop_loss > entry_price else default_stop
    tp = take_profit if take_profit and take_profit < entry_price else default_tp
    return stop, tp


def build_position_plan(
    *,
    ticker: str,
    side: Side,
    entry_price: float,
    rating: str = "Hold",
    entry_reason: str = "",
    trader_plan: str = "",
    thesis: str = "",
) -> PositionPlan:
    """Build a ``PositionPlan`` from agent output and/or config defaults."""
    combined = f"{trader_plan}\n{thesis}".strip()
    parsed_stop = parse_stop_loss(combined)
    parsed_tp = _parse_take_profit(combined)

    if side == "long":
        stop, tp = _coerce_long_levels(entry_price, parsed_stop, parsed_tp)
    else:
        stop, tp = _coerce_short_levels(entry_price, parsed_stop, parsed_tp)

    reason = (entry_reason or thesis or trader_plan or "").strip()
    if len(reason) > 500:
        reason = reason[:497] + "…"

    rules = (
        f"Automatic exits only — no discretionary sell/cover by the manager. "
        f"Close long when price <= stop ${stop:,.2f} or >= take-profit ${tp:,.2f}. "
        f"Close short when price >= stop ${stop:,.2f} or <= take-profit ${tp:,.2f}."
    )
    if side == "short":
        rules = (
            f"Automatic exits only — no discretionary cover by the manager. "
            f"Cover when price >= stop ${stop:,.2f} (adverse move) or "
            f"<= take-profit ${tp:,.2f} (target reached)."
        )

    return PositionPlan(
        entry_reason=reason or f"Opened {side} {ticker} at ${entry_price:,.2f}",
        rules=rules,
        stop_loss=stop,
        take_profit=tp,
        rating_at_entry=rating,
        opened_at=datetime.now(timezone.utc).isoformat(),
        entry_price=entry_price,
        side=side,
    )


def check_plan_exit(
    price: float,
    plan: PositionPlan,
) -> Optional[Literal["stop_loss", "take_profit"]]:
    """Return which rule fired at *price*, or None if the position stays open."""
    if plan.side == "long":
        if price <= plan.stop_loss:
            return "stop_loss"
        if price >= plan.take_profit:
            return "take_profit"
    else:
        if price >= plan.stop_loss:
            return "stop_loss"
        if price <= plan.take_profit:
            return "take_profit"
    return None


def rebase_plan(plan: PositionPlan, new_entry_price: float) -> PositionPlan:
    """Rebuild stop / take-profit levels around a new average entry price.

    Used on scale-ins so SL/TP track the blended cost basis instead of the
    original fill. Distances are preserved as percentages of the prior entry.
    """
    old_entry = plan.entry_price if plan.entry_price > 0 else new_entry_price
    if plan.side == "long":
        stop_pct = (old_entry - plan.stop_loss) / old_entry
        tp_pct = (plan.take_profit - old_entry) / old_entry
        stop = new_entry_price * (1 - stop_pct)
        tp = new_entry_price * (1 + tp_pct)
        rules = (
            f"Automatic exits only — no discretionary sell/cover by the manager. "
            f"Close long when price <= stop ${stop:,.2f} or >= take-profit ${tp:,.2f}."
        )
    else:
        stop_pct = (plan.stop_loss - old_entry) / old_entry
        tp_pct = (old_entry - plan.take_profit) / old_entry
        stop = new_entry_price * (1 + stop_pct)
        tp = new_entry_price * (1 - tp_pct)
        rules = (
            f"Automatic exits only — no discretionary cover by the manager. "
            f"Cover when price >= stop ${stop:,.2f} (adverse move) or "
            f"<= take-profit ${tp:,.2f} (target reached)."
        )
    return PositionPlan(
        entry_reason=plan.entry_reason,
        rules=rules,
        stop_loss=stop,
        take_profit=tp,
        rating_at_entry=plan.rating_at_entry,
        opened_at=plan.opened_at,
        entry_price=new_entry_price,
        side=plan.side,
    )
