"""Trading-day enumeration, price fetch, and signal scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass
import random
from datetime import date, datetime, timedelta
from typing import List, Optional, Tuple

import yfinance as yf

LONG_RATINGS = {"Buy", "Overweight"}
SHORT_RATINGS = {"Sell", "Underweight"}
HOLD_RATINGS = {"Hold"}

_PRICE_TARGET_RE = re.compile(
    r"price\s*target.*?[\$:]?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_STOP_LOSS_RE = re.compile(
    r"stop\s*loss.*?[\$:]?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass
class DailyBar:
    date: str
    open: float
    high: float
    low: float
    close: float


def expected_direction(rating: str) -> Optional[str]:
    """Return UP/DOWN for actionable ratings."""
    if rating in LONG_RATINGS:
        return "UP"
    if rating in SHORT_RATINGS:
        return "DOWN"
    return None


def actual_direction(price_change_pct: Optional[float]) -> Optional[str]:
    if price_change_pct is None:
        return None
    if price_change_pct > 0:
        return "UP"
    if price_change_pct < 0:
        return "DOWN"
    return "FLAT"


def accuracy_verdict_text(
    rating: str,
    price_change_pct: Optional[float],
    correct: Optional[bool],
    score_method: Optional[str] = None,
    score_detail: Optional[str] = None,
) -> str:
    """One-line human verdict for logs and reports."""
    if rating in HOLD_RATINGS:
        return "Held that day — no directional prediction, not scored."
    if score_detail:
        if correct is True:
            return f"CORRECT — {score_detail}"
        if correct is False:
            return f"WRONG — {score_detail}"
    expected = expected_direction(rating)
    actual = actual_direction(price_change_pct)
    if expected is None or actual is None:
        return "Insufficient price data to score."
    if correct is True:
        return f"CORRECT — predicted {expected}, price went {actual}."
    if correct is False:
        return f"WRONG — predicted {expected}, price went {actual}."
    return "Not scored."


def _parse_labeled_price(text: str, label: str, pattern: re.Pattern[str]) -> Optional[float]:
    """Extract a dollar price from a labeled markdown line."""
    label_lower = label.lower()
    for line in text.splitlines():
        if label_lower not in line.lower():
            continue
        match = pattern.search(line)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                continue
    match = pattern.search(text)
    if match:
        try:
            return float(match.group(1).replace(",", ""))
        except ValueError:
            pass
    return None


def parse_price_target(text: str) -> Optional[float]:
    """Extract an optional PM price target from rendered decision markdown."""
    return _parse_labeled_price(text, "price target", _PRICE_TARGET_RE)


def parse_stop_loss(text: str) -> Optional[float]:
    """Extract an optional stop-loss from the trader proposal markdown."""
    return _parse_labeled_price(text, "stop loss", _STOP_LOSS_RE)


def holding_window_dates(
    trading_days: List[str],
    entry_date: str,
    holding_days: int,
) -> List[str]:
    """Return trading days after ``entry_date`` that form the hold window."""
    try:
        idx = trading_days.index(entry_date)
    except ValueError:
        return []
    return trading_days[idx + 1 : idx + 1 + holding_days]


def fetch_holding_bars(
    ticker: str,
    window_dates: List[str],
) -> List[DailyBar]:
    """Fetch daily OHLC bars for each date in ``window_dates``."""
    if not window_dates:
        return []
    start = window_dates[0]
    end = (
        datetime.strptime(window_dates[-1], "%Y-%m-%d") + timedelta(days=1)
    ).strftime("%Y-%m-%d")
    try:
        hist = yf.Ticker(ticker).history(start=start, end=end)
        if hist.empty:
            return []
        bars: List[DailyBar] = []
        for ts, row in hist.iterrows():
            d = ts.strftime("%Y-%m-%d")
            if d not in window_dates:
                continue
            bars.append(
                DailyBar(
                    date=d,
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                )
            )
        return sorted(bars, key=lambda b: b.date)
    except Exception:
        return []


def _same_bar_hit_long(bar: DailyBar, tp: Optional[float], sl: Optional[float]) -> Optional[str]:
    """Return 'sl' or 'tp' if both levels breach on one bar (SL checked first)."""
    sl_hit = sl is not None and bar.low <= sl
    tp_hit = tp is not None and bar.high >= tp
    if sl_hit:
        return "sl"
    if tp_hit:
        return "tp"
    return None


def _same_bar_hit_short(bar: DailyBar, tp: Optional[float], sl: Optional[float]) -> Optional[str]:
    sl_hit = sl is not None and bar.high >= sl
    tp_hit = tp is not None and bar.low <= tp
    if sl_hit:
        return "sl"
    if tp_hit:
        return "tp"
    return None


def normalize_trade_levels(
    entry_price: Optional[float],
    rating: str,
    take_profit: Optional[float],
    stop_loss: Optional[float],
) -> Tuple[Optional[float], Optional[float], str]:
    """Keep only TP/SL levels that make sense relative to entry and side.

    Agents often mention price levels that are not valid stops for the simulated
    trade (e.g. a long protective stop below market on an Underweight signal).
    Invalid levels are dropped so scoring falls back to direction.
    """
    if entry_price is None or entry_price <= 0:
        return take_profit, stop_loss, ""

    notes: List[str] = []
    tp, sl = take_profit, stop_loss

    if tp is not None and sl is not None and abs(tp - sl) < 0.01:
        notes.append(f"ignored TP/SL (same level ${tp:,.2f})")
        return None, None, "; ".join(notes)

    if rating in LONG_RATINGS:
        if sl is not None and sl >= entry_price:
            notes.append(f"ignored SL ${sl:,.2f} (not below entry ${entry_price:,.2f})")
            sl = None
        if tp is not None and tp <= entry_price:
            notes.append(f"ignored TP ${tp:,.2f} (not above entry ${entry_price:,.2f})")
            tp = None
    elif rating in SHORT_RATINGS:
        if sl is not None and sl <= entry_price:
            notes.append(f"ignored SL ${sl:,.2f} (not above entry ${entry_price:,.2f})")
            sl = None
        if tp is not None and tp >= entry_price:
            notes.append(f"ignored TP ${tp:,.2f} (not below entry ${entry_price:,.2f})")
            tp = None

    return tp, sl, "; ".join(notes)


def score_signal_path(
    rating: str,
    bars: List[DailyBar],
    take_profit: Optional[float],
    stop_loss: Optional[float],
    raw_return: Optional[float],
    entry_price: Optional[float] = None,
) -> Tuple[Optional[bool], str, str]:
    """Score a signal by scanning daily bars for TP/SL, else direction at day 5.

    Returns ``(correct, score_method, detail)`` where ``score_method`` is one of
    ``tp``, ``sl``, ``direction``, or ``none``.
    """
    if rating in HOLD_RATINGS:
        return None, "none", "Hold — not scored."

    is_long = rating in LONG_RATINGS
    is_short = rating in SHORT_RATINGS
    if not is_long and not is_short:
        return None, "none", "Unknown rating."

    take_profit, stop_loss, level_note = normalize_trade_levels(
        entry_price, rating, take_profit, stop_loss,
    )

    if take_profit is None and stop_loss is None:
        correct = score_signal(rating, raw_return)
        if correct is None:
            return None, "none", "No valid TP/SL and insufficient return data."
        method = "direction"
        prefix = f"{level_note}. " if level_note else ""
        detail = (
            f"{prefix}Used day-5 direction "
            f"({'correct' if correct else 'wrong'})."
        )
        return correct, method, detail

    for bar in bars:
        if is_long:
            hit = _same_bar_hit_long(bar, take_profit, stop_loss)
        else:
            hit = _same_bar_hit_short(bar, take_profit, stop_loss)

        if hit == "sl":
            detail = f"Stop loss hit on {bar.date} (H={bar.high:,.2f} L={bar.low:,.2f})."
            if level_note:
                detail = f"{level_note}. {detail}"
            return False, "sl", detail
        if hit == "tp":
            detail = f"Take profit hit on {bar.date} (H={bar.high:,.2f} L={bar.low:,.2f})."
            if level_note:
                detail = f"{level_note}. {detail}"
            return True, "tp", detail

    correct = score_signal(rating, raw_return)
    if correct is None:
        return None, "none", "Held 5 days — neither TP nor SL hit; no return data."
    method = "direction"
    prefix = f"{level_note}. " if level_note else ""
    detail = (
        f"{prefix}Neither TP nor SL hit in window — day-5 direction "
        f"({'correct' if correct else 'wrong'})."
    )
    return correct, method, detail


def fetch_close_price(ticker: str, trade_date: str) -> Optional[float]:
    """Return the closing price on ``trade_date``, or None if unavailable."""
    try:
        start = datetime.strptime(trade_date, "%Y-%m-%d")
        end = (start + timedelta(days=1)).strftime("%Y-%m-%d")
        hist = yf.Ticker(ticker).history(start=trade_date, end=end)
        if hist.empty:
            hist = yf.Ticker(ticker).history(
                start=(start - timedelta(days=5)).strftime("%Y-%m-%d"),
                end=end,
            )
        if hist.empty:
            return None
        return float(hist["Close"].iloc[-1])
    except Exception:
        return None


def last_n_trading_days(
    ticker: str,
    n: int,
    end: Optional[date] = None,
) -> List[str]:
    """Return the last ``n`` trading days for ``ticker`` up to ``end`` (inclusive)."""
    end = end or date.today()
    lookback = max(n * 3, 180)
    start = (end - timedelta(days=lookback)).strftime("%Y-%m-%d")
    end_str = (end + timedelta(days=1)).strftime("%Y-%m-%d")
    hist = yf.Ticker(ticker).history(start=start, end=end_str)
    if hist.empty:
        raise ValueError(f"No price history found for {ticker}")

    days = [d.strftime("%Y-%m-%d") for d in hist.index]
    if len(days) < n:
        raise ValueError(
            f"Only {len(days)} trading days available for {ticker}; need {n}"
        )
    return days[-n:]


def sample_trading_days(
    ticker: str,
    n: int,
    pool_days: int = 120,
    holding_days: int = 5,
    end: Optional[date] = None,
    seed: Optional[int] = None,
) -> List[str]:
    """Pick ``n`` random eligible trading days from a historical pool.

    Days near the end of the pool are excluded so forward returns through
    ``holding_days`` are always available.
    """
    end = end or date.today()
    pool = last_n_trading_days(ticker, pool_days, end=end)
    buffer = holding_days + 7
    eligible = pool[:-buffer] if len(pool) > buffer else []
    if len(eligible) < n:
        raise ValueError(
            f"Only {len(eligible)} eligible days for {ticker}; need {n} "
            f"(pool={pool_days}, buffer={buffer})"
        )
    ticker_seed = (seed ^ hash(ticker)) & 0xFFFFFFFF if seed is not None else None
    rng = random.Random(ticker_seed)
    picked = sorted(rng.sample(eligible, n))
    return picked


def trading_days_range(
    ticker: str,
    start_date: str,
    end_date: str,
) -> List[str]:
    """Return all trading days for ``ticker`` from ``start_date`` through ``end_date``."""
    end_str = (
        datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
    ).strftime("%Y-%m-%d")
    hist = yf.Ticker(ticker).history(start=start_date, end=end_str)
    if hist.empty:
        raise ValueError(
            f"No price history for {ticker} between {start_date} and {end_date}"
        )
    return [d.strftime("%Y-%m-%d") for d in hist.index]


def rating_to_side(rating: str) -> Optional[str]:
    """Map a PM rating to long, short, or None (hold / no trade)."""
    if rating in LONG_RATINGS:
        return "long"
    if rating in SHORT_RATINGS:
        return "short"
    return None


def score_signal(
    rating: str,
    raw_return: Optional[float],
) -> Optional[bool]:
    """Return whether the signal was directionally correct, or None if not scored.

    Hold ratings are not scored — callers treat them as a neutral no-trade day.
    """
    if raw_return is None:
        return None
    if rating in HOLD_RATINGS:
        return None
    if rating in LONG_RATINGS:
        return raw_return > 0
    if rating in SHORT_RATINGS:
        return raw_return < 0
    return None


def exit_trading_day(
    trading_days: List[str],
    entry_date: str,
    holding_days: int,
) -> Optional[str]:
    """Return the exit date ``holding_days`` sessions after ``entry_date``."""
    try:
        idx = trading_days.index(entry_date)
    except ValueError:
        return None
    exit_idx = idx + holding_days
    if exit_idx >= len(trading_days):
        return None
    return trading_days[exit_idx]


def price_change_pct(
    entry_price: Optional[float],
    exit_price: Optional[float],
) -> Optional[float]:
    """Return fractional price change from entry to exit."""
    if entry_price is None or exit_price is None or entry_price == 0:
        return None
    return (exit_price - entry_price) / entry_price
