"""Paper trading portfolio: long positions, short positions, cash, and P&L tracking.

Accounting model
----------------
Long positions
  buy()   → cash decreases by (shares × price)
  sell()  → cash increases by (shares × price); realized P&L recorded

Short positions  (forex/CFD-style)
  short() → cash increases by proceeds (shares × entry_price); liability recorded
  cover() → cash decreases by cover cost (shares × cover_price);
             realized P&L = (entry_price - cover_price) × shares

Total portfolio value = cash + Σ long market values − Σ short liabilities (current)
This correctly reflects unrealized P&L for both longs and shorts in real time.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import yfinance as yf

from hedge_fund.config import PORTFOLIO_PATH, STARTING_CAPITAL, TRADES_PATH
from tradingagents.dataflows.symbol_utils import normalize_symbol
from tradingagents.dataflows.stockstats_utils import yf_retry

logger = logging.getLogger(__name__)


class Position:
    """A single open long position."""

    def __init__(self, ticker: str, shares: float, avg_cost: float, entry_date: str) -> None:
        self.ticker = ticker
        self.shares = shares
        self.avg_cost = avg_cost
        self.entry_date = entry_date

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "shares": self.shares,
            "avg_cost": self.avg_cost,
            "entry_date": self.entry_date,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        return cls(
            ticker=d["ticker"],
            shares=d["shares"],
            avg_cost=d["avg_cost"],
            entry_date=d["entry_date"],
        )


class ShortPosition:
    """A single open short position.

    entry_price is the price at which shares were borrowed and sold.
    Profit = (entry_price - cover_price) × shares.
    """

    def __init__(self, ticker: str, shares: float, entry_price: float, entry_date: str) -> None:
        self.ticker = ticker
        self.shares = shares
        self.entry_price = entry_price
        self.entry_date = entry_date

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "shares": self.shares,
            "entry_price": self.entry_price,
            "entry_date": self.entry_date,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ShortPosition":
        return cls(
            ticker=d["ticker"],
            shares=d["shares"],
            entry_price=d["entry_price"],
            entry_date=d["entry_date"],
        )


class Portfolio:
    """Paper trading portfolio with long/short positions, cash, and full P&L tracking.

    All trades execute at the price supplied by the caller (fetched from
    yfinance just before the call). State is persisted atomically to JSON after
    every mutating operation.
    """

    def __init__(
        self,
        path: Path = PORTFOLIO_PATH,
        trades_path: Path = TRADES_PATH,
    ) -> None:
        self._path = Path(path)
        self._trades_path = Path(trades_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._trades_path.parent.mkdir(parents=True, exist_ok=True)

        self.cash: float = STARTING_CAPITAL
        self.positions: Dict[str, Position] = {}
        self.short_positions: Dict[str, ShortPosition] = {}
        self.realized_pnl: float = 0.0
        self.created_at: str = datetime.now(timezone.utc).isoformat()

        self.load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load portfolio state from JSON. Starts fresh if no file exists."""
        if not self._path.exists():
            logger.info(
                "No existing portfolio found — starting fresh with $%.2f", self.cash
            )
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self.cash = data.get("cash", STARTING_CAPITAL)
            self.realized_pnl = data.get("realized_pnl", 0.0)
            self.created_at = data.get("created_at", self.created_at)
            self.positions = {
                ticker: Position.from_dict(pos)
                for ticker, pos in data.get("positions", {}).items()
            }
            self.short_positions = {
                ticker: ShortPosition.from_dict(pos)
                for ticker, pos in data.get("short_positions", {}).items()
            }
            logger.info(
                "Portfolio loaded — cash: $%.2f | longs: %s | shorts: %s",
                self.cash,
                list(self.positions.keys()),
                list(self.short_positions.keys()),
            )
        except Exception as exc:
            logger.error("Failed to load portfolio from %s: %s", self._path, exc)

    def save(self) -> None:
        """Atomically save portfolio state to JSON via tmp-file + replace."""
        data = {
            "cash": self.cash,
            "realized_pnl": self.realized_pnl,
            "created_at": self.created_at,
            "last_updated": datetime.now(timezone.utc).isoformat(),
            "positions": {
                ticker: pos.to_dict() for ticker, pos in self.positions.items()
            },
            "short_positions": {
                ticker: pos.to_dict() for ticker, pos in self.short_positions.items()
            },
        }
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    def get_price(self, ticker: str) -> Optional[float]:
        """Fetch the most recent closing price for a ticker via yfinance."""
        canonical = normalize_symbol(ticker)
        try:
            stock = yf.Ticker(canonical)
            hist = yf_retry(lambda: stock.history(period="5d"))
            if hist.empty:
                return None
            return float(hist["Close"].iloc[-1])
        except Exception as exc:
            logger.warning(
                "Could not fetch price for %s (queried as %s): %s",
                ticker, canonical, exc,
            )
            return None

    def total_value(self, prices: Optional[Dict[str, float]] = None) -> float:
        """Return total portfolio value = cash + long values − short liabilities."""
        total = self.cash
        for ticker, pos in self.positions.items():
            price = (prices or {}).get(ticker) or self.get_price(ticker)
            if price:
                total += pos.shares * price
        for ticker, pos in self.short_positions.items():
            price = (prices or {}).get(ticker) or self.get_price(ticker)
            if price:
                total -= pos.shares * price  # short: current liability subtracted
        return total

    # ------------------------------------------------------------------
    # Long trading
    # ------------------------------------------------------------------

    def buy(self, ticker: str, shares: float, price: float) -> bool:
        """Execute a paper buy order.

        Partially fills if the full cost exceeds available cash.
        Returns True if at least some shares were purchased.
        """
        cost = shares * price
        if cost > self.cash:
            shares = self.cash / price
            cost = shares * price

        if shares <= 1e-8:
            logger.warning(
                "Buy rejected for %s: insufficient cash ($%.2f available)", ticker, self.cash
            )
            return False

        if ticker in self.positions:
            pos = self.positions[ticker]
            total_shares = pos.shares + shares
            pos.avg_cost = (pos.avg_cost * pos.shares + cost) / total_shares
            pos.shares = total_shares
        else:
            self.positions[ticker] = Position(
                ticker=ticker,
                shares=shares,
                avg_cost=price,
                entry_date=datetime.now(timezone.utc).date().isoformat(),
            )

        self.cash -= cost
        self._log_trade("buy", ticker, shares, price)
        self.save()
        logger.info(
            "BUY   %s: %.6f shares @ $%.4f = $%.2f | Cash: $%.2f",
            ticker, shares, price, cost, self.cash,
        )
        return True

    def sell(
        self,
        ticker: str,
        price: float,
        shares: Optional[float] = None,
    ) -> bool:
        """Liquidate a long position (fully or partially).

        Returns True if shares were sold.
        """
        if ticker not in self.positions:
            logger.warning("Sell rejected for %s: no open long position", ticker)
            return False

        pos = self.positions[ticker]
        shares_to_sell = shares if shares is not None else pos.shares
        shares_to_sell = min(shares_to_sell, pos.shares)

        if shares_to_sell <= 1e-8:
            logger.warning("Sell rejected for %s: shares rounds to zero", ticker)
            return False

        proceeds = shares_to_sell * price
        cost_basis = pos.avg_cost * shares_to_sell
        pnl = proceeds - cost_basis
        self.realized_pnl += pnl
        self.cash += proceeds

        if shares_to_sell >= pos.shares - 1e-8:
            del self.positions[ticker]
        else:
            pos.shares -= shares_to_sell

        self._log_trade("sell", ticker, shares_to_sell, price, realized_pnl=pnl)
        self.save()
        logger.info(
            "SELL  %s: %.6f shares @ $%.4f = $%.2f | P&L: $%+.2f | Cash: $%.2f",
            ticker, shares_to_sell, price, proceeds, pnl, self.cash,
        )
        return True

    # ------------------------------------------------------------------
    # Short trading
    # ------------------------------------------------------------------

    def short(self, ticker: str, shares: float, price: float) -> bool:
        """Open (or add to) a short position.

        Proceeds (shares × price) are credited to cash.  The liability
        (shares × current_price) is subtracted in total_value() and snapshot().
        Returns True on success.
        """
        if shares <= 1e-8:
            logger.warning("Short rejected for %s: shares rounds to zero", ticker)
            return False

        proceeds = shares * price
        if ticker in self.short_positions:
            pos = self.short_positions[ticker]
            total = pos.shares + shares
            pos.entry_price = (pos.entry_price * pos.shares + proceeds) / total
            pos.shares = total
        else:
            self.short_positions[ticker] = ShortPosition(
                ticker=ticker,
                shares=shares,
                entry_price=price,
                entry_date=datetime.now(timezone.utc).date().isoformat(),
            )

        self.cash += proceeds  # receive short proceeds
        self._log_trade("short", ticker, shares, price)
        self.save()
        logger.info(
            "SHORT %s: %.6f shares @ $%.4f (+$%.2f proceeds) | Cash: $%.2f",
            ticker, shares, price, proceeds, self.cash,
        )
        return True

    def cover(
        self,
        ticker: str,
        price: float,
        shares: Optional[float] = None,
    ) -> bool:
        """Close (cover) a short position fully or partially.

        Profit = (entry_price − cover_price) × shares.
        Returns True if the cover was executed.
        """
        if ticker not in self.short_positions:
            logger.warning("Cover rejected for %s: no open short position", ticker)
            return False

        pos = self.short_positions[ticker]
        shares_to_cover = shares if shares is not None else pos.shares
        shares_to_cover = min(shares_to_cover, pos.shares)

        if shares_to_cover <= 1e-8:
            logger.warning("Cover rejected for %s: shares rounds to zero", ticker)
            return False

        cover_cost = shares_to_cover * price
        pnl = (pos.entry_price - price) * shares_to_cover
        self.cash -= cover_cost           # pay to buy back the shares
        self.realized_pnl += pnl

        if shares_to_cover >= pos.shares - 1e-8:
            del self.short_positions[ticker]
        else:
            pos.shares -= shares_to_cover

        self._log_trade("cover", ticker, shares_to_cover, price, realized_pnl=pnl)
        self.save()
        logger.info(
            "COVER %s: %.6f shares @ $%.4f cost=$%.2f | P&L: $%+.2f | Cash: $%.2f",
            ticker, shares_to_cover, price, cover_cost, pnl, self.cash,
        )
        return True

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def snapshot(self, prices: Optional[Dict[str, float]] = None) -> dict:
        """Return a full portfolio snapshot with unrealized P&L for longs and shorts."""
        long_snapshots: Dict[str, dict] = {}
        short_snapshots: Dict[str, dict] = {}
        total_long_value = 0.0
        total_short_liability = 0.0

        for ticker, pos in self.positions.items():
            price = (prices or {}).get(ticker) or self.get_price(ticker)
            market_value = pos.shares * price if price is not None else None
            unrealized_pnl = (
                (price - pos.avg_cost) * pos.shares if price is not None else None
            )
            unrealized_pct = (
                (price / pos.avg_cost - 1) * 100
                if price is not None and pos.avg_cost > 0
                else None
            )
            if market_value is not None:
                total_long_value += market_value

            long_snapshots[ticker] = {
                "shares": pos.shares,
                "avg_cost": pos.avg_cost,
                "current_price": price,
                "market_value": market_value,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pct": unrealized_pct,
                "entry_date": pos.entry_date,
            }

        for ticker, pos in self.short_positions.items():
            price = (prices or {}).get(ticker) or self.get_price(ticker)
            liability = pos.shares * price if price is not None else None
            proceeds = pos.shares * pos.entry_price
            unrealized_pnl = (
                (pos.entry_price - price) * pos.shares if price is not None else None
            )
            unrealized_pct = (
                (pos.entry_price / price - 1) * 100
                if price is not None and price > 0
                else None
            )
            if liability is not None:
                total_short_liability += liability

            short_snapshots[ticker] = {
                "shares": pos.shares,
                "entry_price": pos.entry_price,
                "current_price": price,
                "proceeds": proceeds,       # cash received when shorting
                "liability": liability,     # cost to cover now
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pct": unrealized_pct,
                "entry_date": pos.entry_date,
            }

        total = self.cash + total_long_value - total_short_liability
        return {
            "cash": self.cash,
            "total_long_value": total_long_value,
            "total_short_liability": total_short_liability,
            "total_value": total,
            "realized_pnl": self.realized_pnl,
            "positions": long_snapshots,            # long positions (backward compat key)
            "short_positions": short_snapshots,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log_trade(
        self,
        action: str,
        ticker: str,
        shares: float,
        price: float,
        realized_pnl: float = 0.0,
    ) -> None:
        """Append a trade record to the JSONL trade log."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "ticker": ticker,
            "shares": shares,
            "price": price,
            "value": shares * price,
            "realized_pnl": realized_pnl if action in ("sell", "cover") else None,
        }
        with open(self._trades_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
