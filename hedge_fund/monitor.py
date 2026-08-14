"""Fast intraday monitor — alert-only, no LLM calls, no trading.

The monitor ticks every ``MONITOR_INTERVAL_MINUTES`` and decides which
watchlist tickers (if any) deserve a full multi-agent analysis cycle.
It batch-fetches recent price/volume bars for the whole watchlist in a
single yfinance call and evaluates purely quantitative triggers:

* Price moved beyond ``MONITOR_PRICE_MOVE_PCT`` since the ticker's last
  full analysis.
* Latest bar volume spiked above ``MONITOR_VOLUME_SPIKE_RATIO`` × the
  trailing average.
* An open position's unrealized P&L crossed the stop-loss or take-profit
  alert level.

A per-ticker cooldown (``MONITOR_TRIGGER_COOLDOWN_MINUTES``) prevents a
volatile ticker from re-triggering on every tick right after it was
analysed. The monitor never places orders — trading authority stays
entirely with the full pipeline.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from hedge_fund.config import (
    MONITOR_PRICE_MOVE_PCT,
    MONITOR_STOP_LOSS_PCT,
    MONITOR_TAKE_PROFIT_PCT,
    MONITOR_TRIGGER_COOLDOWN_MINUTES,
    MONITOR_VOLUME_SPIKE_RATIO,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Trigger:
    """One ticker that needs a full analysis cycle, and why."""

    ticker: str
    reason: str


@dataclass(frozen=True)
class TickerSnapshot:
    """Latest market data for one ticker, as seen by the monitor."""

    price: float
    volume: Optional[float] = None       # latest bar volume
    avg_volume: Optional[float] = None   # trailing average bar volume


def fetch_market_snapshots(tickers: List[str]) -> Dict[str, TickerSnapshot]:
    """Batch-fetch latest price + volume for *tickers* in one yfinance call.

    Uses hourly bars over the last 5 days: the final bar gives the latest
    price/volume, the preceding bars give the trailing volume average.
    Tickers that fail to fetch are simply absent from the result.
    """
    if not tickers:
        return {}

    import yfinance as yf
    from tradingagents.dataflows.stockstats_utils import yf_retry
    from tradingagents.dataflows.symbol_utils import normalize_symbol

    canonical = {ticker: normalize_symbol(ticker) for ticker in tickers}
    try:
        from hedge_fund.portfolio import yf_fetch_lock

        with yf_fetch_lock:
            data = yf_retry(
                lambda: yf.download(
                    list(canonical.values()),
                    period="5d",
                    interval="1h",
                    group_by="ticker",
                    progress=False,
                    threads=False,
                )
            )
    except Exception as exc:
        logger.warning("Monitor batch fetch failed: %s", exc)
        return {}

    snapshots: Dict[str, TickerSnapshot] = {}
    for ticker, symbol in canonical.items():
        try:
            if len(canonical) == 1 and "Close" in data.columns:
                frame = data
            else:
                frame = data[symbol]
            frame = frame.dropna(subset=["Close"])
            if frame.empty:
                continue
            price = float(frame["Close"].iloc[-1])
            volume = float(frame["Volume"].iloc[-1])
            prior = frame["Volume"].iloc[:-1]
            prior = prior[prior > 0]
            avg_volume = float(prior.mean()) if len(prior) else None
            snapshots[ticker] = TickerSnapshot(
                price=price, volume=volume, avg_volume=avg_volume
            )
        except Exception as exc:
            logger.warning("Monitor could not parse data for %s: %s", ticker, exc)
    return snapshots


class Monitor:
    """Quantitative trigger engine for the intraday monitor loop.

    Stateful across ticks: remembers each ticker's price at its last full
    analysis (the baseline for move detection) and when it last triggered
    (for the cooldown).
    """

    def __init__(
        self,
        *,
        price_move_pct: float = MONITOR_PRICE_MOVE_PCT,
        volume_spike_ratio: float = MONITOR_VOLUME_SPIKE_RATIO,
        stop_loss_pct: float = MONITOR_STOP_LOSS_PCT,
        take_profit_pct: float = MONITOR_TAKE_PROFIT_PCT,
        cooldown_minutes: float = MONITOR_TRIGGER_COOLDOWN_MINUTES,
    ) -> None:
        self.price_move_pct = price_move_pct
        self.volume_spike_ratio = volume_spike_ratio
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.cooldown = timedelta(minutes=cooldown_minutes)

        self._baseline_prices: Dict[str, float] = {}
        self._cooldown_until: Dict[str, datetime] = {}

    # ------------------------------------------------------------------

    @staticmethod
    def _now(now: Optional[datetime] = None) -> datetime:
        return now or datetime.now(timezone.utc)

    def record_analysis(
        self,
        prices: Dict[str, float],
        now: Optional[datetime] = None,
    ) -> None:
        """Record that a full analysis just ran at *prices*.

        Resets the move baseline and starts the cooldown for every ticker
        included in the cycle.
        """
        now = self._now(now)
        for ticker, price in prices.items():
            if price:
                self._baseline_prices[ticker] = price
            self._cooldown_until[ticker] = now + self.cooldown

    def in_cooldown(self, ticker: str, now: Optional[datetime] = None) -> bool:
        until = self._cooldown_until.get(ticker)
        return until is not None and self._now(now) < until

    # ------------------------------------------------------------------

    def check(
        self,
        tickers: List[str],
        positions: Optional[Dict[str, dict]] = None,
        snapshots: Optional[Dict[str, TickerSnapshot]] = None,
        now: Optional[datetime] = None,
    ) -> List[Trigger]:
        """Evaluate triggers for *tickers* and return those needing analysis.

        Args:
            tickers: Current watchlist.
            positions: ``{ticker: {"avg_cost"/"entry_price": float, "side": ...}}``
                style mapping from ``Portfolio.snapshot()`` — both ``positions``
                and ``short_positions`` entries may be merged in by the caller.
            snapshots: Pre-fetched market data; fetched here when omitted.
            now: Injectable clock for tests.
        """
        now = self._now(now)
        if snapshots is None:
            snapshots = fetch_market_snapshots(tickers)

        triggers: List[Trigger] = []
        for ticker in tickers:
            snap = snapshots.get(ticker)
            if snap is None or not snap.price:
                continue
            if self.in_cooldown(ticker, now):
                continue

            reason = self._evaluate(ticker, snap, (positions or {}).get(ticker))
            if reason:
                logger.info("Monitor trigger — %s: %s", ticker, reason)
                self._cooldown_until[ticker] = now + self.cooldown
                triggers.append(Trigger(ticker=ticker, reason=reason))

        return triggers

    # ------------------------------------------------------------------

    def _evaluate(
        self,
        ticker: str,
        snap: TickerSnapshot,
        position: Optional[dict],
    ) -> Optional[str]:
        """Return a trigger reason for *ticker*, or None if nothing fired."""
        # 1. Price move since last full analysis
        baseline = self._baseline_prices.get(ticker)
        if baseline and baseline > 0:
            move_pct = (snap.price - baseline) / baseline * 100
            if abs(move_pct) >= self.price_move_pct:
                return (
                    f"price moved {move_pct:+.2f}% since last analysis "
                    f"(threshold {self.price_move_pct:.1f}%)"
                )
        else:
            # Never analysed before — establish a baseline silently.
            self._baseline_prices[ticker] = snap.price

        # 2. Volume spike vs trailing average
        if (
            snap.volume
            and snap.avg_volume
            and snap.avg_volume > 0
            and snap.volume / snap.avg_volume >= self.volume_spike_ratio
        ):
            return (
                f"volume spike {snap.volume / snap.avg_volume:.1f}x trailing "
                f"average (threshold {self.volume_spike_ratio:.1f}x)"
            )

        # 3. Open-position P&L crossing stop-loss / take-profit alert levels
        if position:
            pnl_pct = self._position_pnl_pct(snap.price, position)
            if pnl_pct is not None:
                if pnl_pct <= -self.stop_loss_pct:
                    return (
                        f"position down {pnl_pct:.2f}% — stop-loss alert "
                        f"({self.stop_loss_pct:.1f}%)"
                    )
                if pnl_pct >= self.take_profit_pct:
                    return (
                        f"position up {pnl_pct:+.2f}% — take-profit alert "
                        f"({self.take_profit_pct:.1f}%)"
                    )

        return None

    @staticmethod
    def _position_pnl_pct(price: float, position: dict) -> Optional[float]:
        """Unrealized P&L % for a long (avg_cost) or short (entry_price) position."""
        avg_cost = position.get("avg_cost")
        if avg_cost:
            return (price / avg_cost - 1) * 100
        entry_price = position.get("entry_price")
        if entry_price and price > 0:
            return (entry_price / price - 1) * 100
        return None
