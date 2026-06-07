"""Leveraged in-memory portfolio for backtest simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class OpenTrade:
    ticker: str
    side: str  # "long" or "short"
    entry_date: str
    exit_date: str
    entry_price: float
    notional: float
    shares: float


@dataclass
class ClosedTrade:
    ticker: str
    side: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    notional: float
    shares: float
    pnl: float
    pnl_pct: float


class LeveragedPortfolio:
    """Single-ticker leveraged CFD-style portfolio (in-memory only)."""

    def __init__(
        self,
        starting_capital: float,
        leverage: float = 5.0,
        position_pct: float = 0.10,
    ) -> None:
        self.starting_capital = starting_capital
        self.equity = starting_capital
        self.leverage = leverage
        self.position_pct = position_pct
        self.open_trade: Optional[OpenTrade] = None
        self.closed_trades: List[ClosedTrade] = []
        self.equity_curve: List[tuple[str, float]] = []

    @property
    def is_flat(self) -> bool:
        return self.open_trade is None

    def _notional_for_trade(self) -> float:
        margin = self.equity * self.position_pct
        return margin * self.leverage

    def open_position(
        self,
        ticker: str,
        side: str,
        price: float,
        entry_date: str,
        exit_date: str,
    ) -> bool:
        """Open a leveraged long or short if flat."""
        if not self.is_flat or price <= 0:
            return False

        notional = self._notional_for_trade()
        shares = notional / price
        self.open_trade = OpenTrade(
            ticker=ticker,
            side=side,
            entry_date=entry_date,
            exit_date=exit_date,
            entry_price=price,
            notional=notional,
            shares=shares,
        )
        return True

    def close_position(self, price: float, exit_date: str) -> Optional[ClosedTrade]:
        """Close the open trade at ``price`` and update equity."""
        if self.open_trade is None or price <= 0:
            return None

        trade = self.open_trade
        if trade.side == "long":
            pnl_pct = (price - trade.entry_price) / trade.entry_price
        else:
            pnl_pct = (trade.entry_price - price) / trade.entry_price

        pnl = trade.notional * pnl_pct
        self.equity += pnl

        closed = ClosedTrade(
            ticker=trade.ticker,
            side=trade.side,
            entry_date=trade.entry_date,
            exit_date=exit_date,
            entry_price=trade.entry_price,
            exit_price=price,
            notional=trade.notional,
            shares=trade.shares,
            pnl=pnl,
            pnl_pct=pnl_pct,
        )
        self.closed_trades.append(closed)
        self.open_trade = None
        return closed

    def mark_equity(self, as_of: str) -> None:
        """Record equity snapshot (flat between trades)."""
        self.equity_curve.append((as_of, self.equity))

    def total_return_pct(self) -> float:
        if self.starting_capital <= 0:
            return 0.0
        return (self.equity / self.starting_capital - 1) * 100
