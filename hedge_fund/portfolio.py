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
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yfinance as yf

from hedge_fund.config import (
    MAX_GROSS_SHORT_PCT,
    PORTFOLIO_PATH,
    STARTING_CAPITAL,
    TRADES_PATH,
)
from hedge_fund.trade_rules import (
    ForcedExit,
    PositionPlan,
    build_position_plan,
    check_plan_exit,
    rebase_plan,
)
from tradingagents.dataflows.symbol_utils import normalize_symbol
from tradingagents.dataflows.stockstats_utils import yf_retry

logger = logging.getLogger(__name__)

# Serialize yfinance calls — parallel threads=True downloads leak SQLite cache FDs.
yf_fetch_lock = threading.Lock()

# Align marks with the monitor (hourly bars) so stop/TP checks and fills agree.
_PRICE_HISTORY_PERIOD = "5d"
_PRICE_HISTORY_INTERVAL = "1h"


class PortfolioLoadError(RuntimeError):
    """Raised when an existing portfolio file cannot be parsed safely."""


def _is_emfile(exc: BaseException) -> bool:
    if isinstance(exc, OSError) and exc.errno == 24:
        return True
    cause = getattr(exc, "__cause__", None)
    return isinstance(cause, OSError) and cause.errno == 24


def _valid_price(value: Optional[float]) -> Optional[float]:
    """Return *value* when it is a finite positive price, else ``None``."""
    if value is None:
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    return price


class Position:
    """A single open long position."""

    def __init__(
        self,
        ticker: str,
        shares: float,
        avg_cost: float,
        entry_date: str,
        plan: Optional[PositionPlan] = None,
    ) -> None:
        self.ticker = ticker
        self.shares = shares
        self.avg_cost = avg_cost
        self.entry_date = entry_date
        self.plan = plan

    def to_dict(self) -> dict:
        data = {
            "ticker": self.ticker,
            "shares": self.shares,
            "avg_cost": self.avg_cost,
            "entry_date": self.entry_date,
        }
        if self.plan:
            data["plan"] = self.plan.to_dict()
        return data

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        plan_data = d.get("plan")
        return cls(
            ticker=d["ticker"],
            shares=d["shares"],
            avg_cost=d["avg_cost"],
            entry_date=d["entry_date"],
            plan=PositionPlan.from_dict(plan_data) if plan_data else None,
        )


class ShortPosition:
    """A single open short position.

    entry_price is the price at which shares were borrowed and sold.
    Profit = (entry_price - cover_price) × shares.
    """

    def __init__(
        self,
        ticker: str,
        shares: float,
        entry_price: float,
        entry_date: str,
        plan: Optional[PositionPlan] = None,
    ) -> None:
        self.ticker = ticker
        self.shares = shares
        self.entry_price = entry_price
        self.entry_date = entry_date
        self.plan = plan

    def to_dict(self) -> dict:
        data = {
            "ticker": self.ticker,
            "shares": self.shares,
            "entry_price": self.entry_price,
            "entry_date": self.entry_date,
        }
        if self.plan:
            data["plan"] = self.plan.to_dict()
        return data

    @classmethod
    def from_dict(cls, d: dict) -> "ShortPosition":
        plan_data = d.get("plan")
        return cls(
            ticker=d["ticker"],
            shares=d["shares"],
            entry_price=d["entry_price"],
            entry_date=d["entry_date"],
            plan=PositionPlan.from_dict(plan_data) if plan_data else None,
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
        # When True, refuse to save so a corrupt load cannot wipe the on-disk book.
        self._load_corrupt: bool = False

        self.load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load portfolio state from JSON. Starts fresh if no file exists.

        Fail-closed: if the file exists but cannot be parsed, quarantine it and
        raise ``PortfolioLoadError`` so callers never trade on an empty book
        and then overwrite real capital.
        """
        if not self._path.exists():
            logger.info(
                "No existing portfolio found — starting fresh with $%.2f", self.cash
            )
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            cash = float(data.get("cash", STARTING_CAPITAL))
            realized_pnl = float(data.get("realized_pnl", 0.0))
            created_at = data.get("created_at", self.created_at)
            positions = {
                ticker: Position.from_dict(pos)
                for ticker, pos in data.get("positions", {}).items()
            }
            short_positions = {
                ticker: ShortPosition.from_dict(pos)
                for ticker, pos in data.get("short_positions", {}).items()
            }
        except Exception as exc:
            self._load_corrupt = True
            quarantined = self._quarantine_corrupt_file()
            logger.error(
                "Failed to load portfolio from %s: %s (quarantined → %s)",
                self._path, exc, quarantined,
            )
            raise PortfolioLoadError(
                f"Corrupt portfolio at {self._path}: {exc}. "
                f"File quarantined to {quarantined}. Refusing to start with empty book."
            ) from exc

        self.cash = cash
        self.realized_pnl = realized_pnl
        self.created_at = created_at
        self.positions = positions
        self.short_positions = short_positions
        self._load_corrupt = False
        logger.info(
            "Portfolio loaded — cash: $%.2f | longs: %s | shorts: %s",
            self.cash,
            list(self.positions.keys()),
            list(self.short_positions.keys()),
        )

    def _quarantine_corrupt_file(self) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = self._path.with_name(f"{self._path.name}.corrupt.{stamp}")
        try:
            self._path.replace(dest)
        except OSError:
            dest = self._path
        return dest

    def save(self) -> None:
        """Atomically save portfolio state to JSON via tmp-file + replace."""
        if self._load_corrupt:
            raise PortfolioLoadError(
                f"Refusing to save portfolio — prior load of {self._path} failed"
            )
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
        """Fetch the most recent hourly close for a ticker via yfinance."""
        canonical = normalize_symbol(ticker)
        try:
            with yf_fetch_lock:
                stock = yf.Ticker(canonical)
                hist = yf_retry(
                    lambda: stock.history(
                        period=_PRICE_HISTORY_PERIOD,
                        interval=_PRICE_HISTORY_INTERVAL,
                    )
                )
            if hist.empty:
                return None
            return _valid_price(float(hist["Close"].iloc[-1]))
        except Exception as exc:
            logger.warning(
                "Could not fetch price for %s (queried as %s): %s",
                ticker, canonical, exc,
            )
            return None

    def get_prices(self, tickers: list) -> Dict[str, float]:
        """Fetch latest hourly closes for many tickers in one batched call.

        Uses the same ``1h`` interval as the monitor so stop/TP checks and
        paper fills share one mark. Falls back to per-ticker ``get_price``
        for any symbol the batched download misses.
        """
        tickers = list(dict.fromkeys(tickers))
        prices: Dict[str, float] = {}
        if not tickers:
            return prices

        canonical = {ticker: normalize_symbol(ticker) for ticker in tickers}
        batch_failed_emfile = False
        try:
            with yf_fetch_lock:
                data = yf_retry(
                    lambda: yf.download(
                        list(canonical.values()),
                        period=_PRICE_HISTORY_PERIOD,
                        interval=_PRICE_HISTORY_INTERVAL,
                        group_by="ticker",
                        progress=False,
                        threads=False,
                    )
                )
            for ticker, symbol in canonical.items():
                try:
                    frame = data if len(canonical) == 1 and "Close" in data.columns else data[symbol]
                    closes = frame["Close"].dropna()
                    if not closes.empty:
                        price = _valid_price(float(closes.iloc[-1]))
                        if price is not None:
                            prices[ticker] = price
                except Exception:
                    pass
        except Exception as exc:
            batch_failed_emfile = _is_emfile(exc)
            logger.warning("Batched price fetch failed: %s", exc)

        if not batch_failed_emfile:
            for ticker in tickers:
                if _valid_price(prices.get(ticker)) is None:
                    price = self.get_price(ticker)
                    if price is not None:
                        prices[ticker] = price
                    else:
                        prices.pop(ticker, None)
        elif not prices:
            logger.error(
                "Skipping per-ticker price fallback after EMFILE — "
                "restart the manager to recover file descriptors"
            )
        return prices

    def total_value(self, prices: Optional[Dict[str, float]] = None) -> float:
        """Return total portfolio value = cash + long values − short liabilities."""
        total = self.cash
        for ticker, pos in self.positions.items():
            price = _valid_price((prices or {}).get(ticker)) or self.get_price(ticker)
            if price is not None:
                total += pos.shares * price
        for ticker, pos in self.short_positions.items():
            price = _valid_price((prices or {}).get(ticker)) or self.get_price(ticker)
            if price is not None:
                total -= pos.shares * price  # short: current liability subtracted
        return total

    # ------------------------------------------------------------------
    # Long trading
    # ------------------------------------------------------------------

    def buy(
        self,
        ticker: str,
        shares: float,
        price: float,
        plan: Optional[PositionPlan] = None,
    ) -> Optional[float]:
        """Execute a paper buy order.

        Partially fills if the full cost exceeds available cash.
        Returns the number of shares purchased, or ``None`` if rejected.
        On scale-in, rebases the position plan to the new average cost.
        """
        cost = shares * price
        if cost > self.cash:
            shares = self.cash / price
            cost = shares * price

        if shares <= 1e-8:
            logger.warning(
                "Buy rejected for %s: insufficient cash ($%.2f available)", ticker, self.cash
            )
            return None

        if ticker in self.positions:
            pos = self.positions[ticker]
            total_shares = pos.shares + shares
            pos.avg_cost = (pos.avg_cost * pos.shares + cost) / total_shares
            pos.shares = total_shares
            base_plan = plan or pos.plan
            if base_plan is not None:
                pos.plan = rebase_plan(base_plan, pos.avg_cost)
        else:
            entry_plan = plan or build_position_plan(
                ticker=ticker,
                side="long",
                entry_price=price,
            )
            self.positions[ticker] = Position(
                ticker=ticker,
                shares=shares,
                avg_cost=price,
                entry_date=datetime.now(timezone.utc).date().isoformat(),
                plan=entry_plan,
            )

        self.cash -= cost
        self._log_trade("buy", ticker, shares, price)
        self.save()
        logger.info(
            "BUY   %s: %.6f shares @ $%.4f = $%.2f | Cash: $%.2f",
            ticker, shares, price, cost, self.cash,
        )
        return shares

    def sell(
        self,
        ticker: str,
        price: float,
        shares: Optional[float] = None,
        *,
        forced: bool = False,
        exit_reason: Optional[str] = None,
    ) -> bool:
        """Liquidate a long position (fully or partially).

        Positions with a ``PositionPlan`` cannot be sold unless *forced* is
        True (used by ``enforce_exits`` for stop-loss / take-profit).
        Returns True if shares were sold.
        """
        if ticker not in self.positions:
            logger.warning("Sell rejected for %s: no open long position", ticker)
            return False

        pos = self.positions[ticker]
        if pos.plan and not forced:
            logger.warning(
                "Sell rejected for %s: protected by plan (SL $%.2f / TP $%.2f)",
                ticker, pos.plan.stop_loss, pos.plan.take_profit,
            )
            return False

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

        self._log_trade(
            "sell", ticker, shares_to_sell, price,
            realized_pnl=pnl, exit_reason=exit_reason,
        )
        self.save()
        logger.info(
            "SELL  %s: %.6f shares @ $%.4f = $%.2f | P&L: $%+.2f | Cash: $%.2f%s",
            ticker, shares_to_sell, price, proceeds, pnl, self.cash,
            f" | {exit_reason}" if exit_reason else "",
        )
        return True

    # ------------------------------------------------------------------
    # Short trading
    # ------------------------------------------------------------------

    def short(
        self,
        ticker: str,
        shares: float,
        price: float,
        plan: Optional[PositionPlan] = None,
        prices: Optional[Dict[str, float]] = None,
    ) -> Optional[float]:
        """Open (or add to) a short position.

        Proceeds (shares × price) are credited to cash.  The liability
        (shares × current_price) is subtracted in total_value() and snapshot().
        Rejected when the new gross short notional would exceed
        ``MAX_GROSS_SHORT_PCT`` of portfolio value.
        Returns the number of shares shorted, or ``None`` if rejected.
        On scale-in, rebases the position plan to the new average entry.
        """
        if shares <= 1e-8:
            logger.warning("Short rejected for %s: shares rounds to zero", ticker)
            return None

        tv = self.total_value(prices)
        existing_liability = 0.0
        for t, pos in self.short_positions.items():
            if t == ticker:
                continue
            px = _valid_price((prices or {}).get(t)) or pos.entry_price
            existing_liability += pos.shares * px

        prior_shares = (
            self.short_positions[ticker].shares if ticker in self.short_positions else 0.0
        )
        new_liability = existing_liability + (prior_shares + shares) * price
        max_gross = tv * MAX_GROSS_SHORT_PCT
        if new_liability > max_gross + 1e-6:
            headroom = max_gross - (existing_liability + prior_shares * price)
            if headroom <= 1e-6:
                logger.warning(
                    "Short rejected for %s: gross short at cap "
                    "(liability $%.2f / max $%.2f, portfolio $%.2f)",
                    ticker, existing_liability + prior_shares * price, max_gross, tv,
                )
                return None
            shares = headroom / price
            if shares <= 1e-8:
                return None
            new_liability = existing_liability + (prior_shares + shares) * price

        proceeds = shares * price
        if ticker in self.short_positions:
            pos = self.short_positions[ticker]
            total = pos.shares + shares
            pos.entry_price = (pos.entry_price * pos.shares + proceeds) / total
            pos.shares = total
            base_plan = plan or pos.plan
            if base_plan is not None:
                pos.plan = rebase_plan(base_plan, pos.entry_price)
        else:
            entry_plan = plan or build_position_plan(
                ticker=ticker,
                side="short",
                entry_price=price,
            )
            self.short_positions[ticker] = ShortPosition(
                ticker=ticker,
                shares=shares,
                entry_price=price,
                entry_date=datetime.now(timezone.utc).date().isoformat(),
                plan=entry_plan,
            )

        self.cash += proceeds  # receive short proceeds
        self._log_trade("short", ticker, shares, price)
        self.save()
        logger.info(
            "SHORT %s: %.6f shares @ $%.4f (+$%.2f proceeds) | Cash: $%.2f",
            ticker, shares, price, proceeds, self.cash,
        )
        return shares

    def cover(
        self,
        ticker: str,
        price: float,
        shares: Optional[float] = None,
        *,
        forced: bool = False,
        exit_reason: Optional[str] = None,
    ) -> bool:
        """Close (cover) a short position fully or partially.

        Positions with a ``PositionPlan`` cannot be covered unless *forced*
        is True (used by ``enforce_exits`` for stop-loss / take-profit).
        Discretionary covers require enough cash; forced covers may drive
        cash negative so stop-loss exits always execute.
        Profit = (entry_price − cover_price) × shares.
        Returns True if the cover was executed.
        """
        if ticker not in self.short_positions:
            logger.warning("Cover rejected for %s: no open short position", ticker)
            return False

        pos = self.short_positions[ticker]
        if pos.plan and not forced:
            logger.warning(
                "Cover rejected for %s: protected by plan (SL $%.2f / TP $%.2f)",
                ticker, pos.plan.stop_loss, pos.plan.take_profit,
            )
            return False

        shares_to_cover = shares if shares is not None else pos.shares
        shares_to_cover = min(shares_to_cover, pos.shares)

        if shares_to_cover <= 1e-8:
            logger.warning("Cover rejected for %s: shares rounds to zero", ticker)
            return False

        cover_cost = shares_to_cover * price
        if cover_cost > self.cash + 1e-8 and not forced:
            logger.warning(
                "Cover rejected for %s: insufficient cash "
                "(need $%.2f, have $%.2f)",
                ticker, cover_cost, self.cash,
            )
            return False

        pnl = (pos.entry_price - price) * shares_to_cover
        self.cash -= cover_cost           # pay to buy back the shares
        self.realized_pnl += pnl

        if shares_to_cover >= pos.shares - 1e-8:
            del self.short_positions[ticker]
        else:
            pos.shares -= shares_to_cover

        self._log_trade(
            "cover", ticker, shares_to_cover, price,
            realized_pnl=pnl, exit_reason=exit_reason,
        )
        self.save()
        logger.info(
            "COVER %s: %.6f shares @ $%.4f cost=$%.2f | P&L: $%+.2f | Cash: $%.2f%s",
            ticker, shares_to_cover, price, cover_cost, pnl, self.cash,
            f" | {exit_reason}" if exit_reason else "",
        )
        return True

    def enforce_exits(
        self,
        prices: Optional[Dict[str, float]] = None,
    ) -> List[ForcedExit]:
        """Close positions automatically when stop-loss or take-profit is hit.

        Legacy positions without a plan receive default rules before checking.
        Returns a list of exits that were executed.
        """
        prices = dict(prices or {})
        tickers = list(self.positions) + list(self.short_positions)
        for ticker in tickers:
            if ticker not in prices:
                price = self.get_price(ticker)
                if price is not None:
                    prices[ticker] = price

        exits: List[ForcedExit] = []
        plans_assigned = False

        for ticker, pos in list(self.positions.items()):
            price = _valid_price(prices.get(ticker))
            if price is None:
                continue
            if pos.plan is None:
                pos.plan = build_position_plan(
                    ticker=ticker,
                    side="long",
                    entry_price=pos.avg_cost,
                    entry_reason="Legacy position — default stop/take-profit rules applied",
                )
                plans_assigned = True
            reason = check_plan_exit(price, pos.plan)
            if reason is None:
                continue
            plan = pos.plan
            if self.sell(ticker, price, forced=True, exit_reason=reason):
                exits.append(ForcedExit(
                    ticker=ticker,
                    side="long",
                    action="sell",
                    price=price,
                    reason=reason,
                    plan=plan,
                ))

        for ticker, pos in list(self.short_positions.items()):
            price = _valid_price(prices.get(ticker))
            if price is None:
                continue
            if pos.plan is None:
                pos.plan = build_position_plan(
                    ticker=ticker,
                    side="short",
                    entry_price=pos.entry_price,
                    entry_reason="Legacy position — default stop/take-profit rules applied",
                )
                plans_assigned = True
            reason = check_plan_exit(price, pos.plan)
            if reason is None:
                continue
            plan = pos.plan
            if self.cover(ticker, price, forced=True, exit_reason=reason):
                exits.append(ForcedExit(
                    ticker=ticker,
                    side="short",
                    action="cover",
                    price=price,
                    reason=reason,
                    plan=plan,
                ))

        if exits or plans_assigned:
            self.save()
        return exits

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
            price = _valid_price((prices or {}).get(ticker)) or self.get_price(ticker)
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
                "plan": pos.plan.to_dict() if pos.plan else None,
            }

        for ticker, pos in self.short_positions.items():
            price = _valid_price((prices or {}).get(ticker)) or self.get_price(ticker)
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
                "plan": pos.plan.to_dict() if pos.plan else None,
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
        exit_reason: Optional[str] = None,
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
            "exit_reason": exit_reason,
        }
        with open(self._trades_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
