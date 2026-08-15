"""Deterministic market-data verification snapshot.

The market analyst is an LLM that can confabulate exact numbers — citing a
Bollinger band or a "historically validated bounce" that the underlying data
doesn't support (#830). This module computes a ground-truth snapshot (latest
OHLCV row on or before the analysis date, common indicators, recent closes)
the analyst is told to treat as the source of truth for any exact numeric
claim. Deterministic, no LLM involved.
"""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
from stockstats import wrap

from tradingagents.dataflows.stockstats_utils import load_ohlcv

# Day-trading focused indicator set for the verified snapshot.
DEFAULT_SNAPSHOT_INDICATORS: tuple[str, ...] = (
    "close_10_ema", "close_20_sma", "close_50_sma",
    "rsi", "cci", "mfi", "adx",
    "boll", "boll_ub", "boll_lb",
    "macd", "macdh", "atr",
)


def _verified_rows(symbol: str, curr_date: str) -> pd.DataFrame:
    """OHLCV on or before curr_date, date-sorted. Raises if nothing usable.

    ``load_ohlcv`` already normalizes the Date column and filters out
    look-ahead rows, but we re-apply the cutoff defensively — this is a
    verification path, so it must not trust its input to be pre-filtered.
    """
    data = load_ohlcv(symbol, curr_date)
    if data is None or data.empty:
        raise ValueError(f"No OHLCV data available for {symbol}.")

    df = data.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df[df["Date"] <= pd.to_datetime(curr_date)].sort_values("Date")
    if df.empty:
        raise ValueError(f"No OHLCV rows on or before {curr_date} for {symbol}.")
    return df


def _fmt(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def compute_market_snapshot(
    symbol: str,
    curr_date: str,
    look_back_days: int = 30,
    stop_atr_multiple: float = 2.0,
) -> dict:
    """Compute structured price structure for *symbol* — no LLM involved.

    The prose snapshot above is written for an LLM to read. This returns the
    same ground truth as data, so downstream agents that need exact numbers
    (above all the trader, which sets stop levels that become live automatic
    exits) anchor to a computed ATR rather than to a figure quoted through
    two layers of someone else's prose.

    Deliberately derived rather than model-generated: asking an LLM to emit a
    structured snapshot alongside its tool loop is both provider-fragile and
    re-opens the confabulation hole this module exists to close.

    Returns a dict with ``last_close``, ``atr_14``, ``atr_pct``, ``regime``,
    ``support``, ``resistance``, and ``suggested_stop_distance``. Raises
    ValueError when no usable OHLCV data exists; callers should fail open.
    """
    df = _verified_rows(symbol, curr_date)
    stock_df = wrap(df.copy())

    def _indicator(name: str) -> Optional[float]:
        try:
            stock_df[name]
            value = stock_df.iloc[-1][name]
            return None if pd.isna(value) else float(value)
        except Exception:  # noqa: BLE001 — one bad indicator must not sink the snapshot
            return None

    last_close = float(df.iloc[-1]["Close"])
    atr = _indicator("atr")
    adx = _indicator("adx")
    sma_20 = _indicator("close_20_sma")
    sma_50 = _indicator("close_50_sma")

    # Regime from trend strength (ADX) and position relative to the 20 SMA.
    # ADX measures strength, not direction, so the SMA supplies the sign.
    # The 20-25 band is reported as unclear rather than forced into a bucket.
    if adx is None or sma_20 is None:
        regime = "unclear"
    elif adx >= 25:
        regime = "trending_up" if last_close > sma_20 else "trending_down"
    elif adx < 20:
        regime = "range"
    else:
        regime = "unclear"

    window = max(1, min(int(look_back_days), len(df)))
    recent = df.tail(window)
    support = float(recent["Low"].min())
    resistance = float(recent["High"].max())

    atr_pct = (atr / last_close * 100) if atr and last_close else None
    # Sized for a multi-day swing hold: a stop inside ~1 ATR is taken out by
    # ordinary session noise well before the thesis has had time to play out.
    stop_distance = (atr * stop_atr_multiple) if atr else None

    return {
        "last_close": last_close,
        "atr_14": atr,
        "atr_pct": atr_pct,
        "adx": adx,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "regime": regime,
        "support": support,
        "resistance": resistance,
        "lookback_days": window,
        "suggested_stop_distance": stop_distance,
        "as_of": _fmt(df.iloc[-1]["Date"]),
    }


def build_verified_market_snapshot(
    symbol: str,
    curr_date: str,
    look_back_days: int = 30,
    indicators: Optional[Iterable[str]] = None,
) -> str:
    """Render a ground-truth snapshot: latest OHLCV row, indicators, recent closes."""
    # `df` keeps the original capitalized OHLCV columns (Open/High/Low/Close/
    # Volume); stockstats `wrap()` lowercases columns and adds indicator
    # columns, so read raw prices from `df` and indicators from `stock_df`.
    df = _verified_rows(symbol, curr_date)
    stock_df = wrap(df.copy())

    selected = tuple(indicators or DEFAULT_SNAPSHOT_INDICATORS)
    indicator_values: dict[str, str] = {}
    for name in selected:
        try:
            stock_df[name]  # triggers stockstats calculation
            indicator_values[name] = _fmt(stock_df.iloc[-1][name])
        except Exception as exc:  # noqa: BLE001 — one bad indicator shouldn't sink the snapshot
            indicator_values[name] = f"N/A ({type(exc).__name__})"

    latest = df.iloc[-1]
    latest_date = _fmt(latest["Date"])
    window = max(1, min(int(look_back_days), 30))
    recent = df.tail(window)

    lines = [
        f"## Verified market data snapshot for {symbol.upper()}",
        "",
        f"- Requested analysis date: {curr_date}",
        f"- Latest trading row used: {latest_date}",
        "- Rows after the requested analysis date are excluded before verification.",
        "",
        "### Latest verified OHLCV row",
        "",
        "| Field | Value |",
        "|---|---:|",
    ]
    for field in ("Open", "High", "Low", "Close", "Volume"):
        lines.append(f"| {field} | {_fmt(latest.get(field))} |")

    lines += ["", "### Verified technical indicators (latest row)", "",
              "| Indicator | Value |", "|---|---:|"]
    for name, value in indicator_values.items():
        lines.append(f"| {name} | {value} |")

    lines += ["", f"### Recent verified closes (last {len(recent)} rows)", "",
              "| Date | Close |", "|---|---:|"]
    for _, row in recent.iterrows():
        lines.append(f"| {_fmt(row['Date'])} | {_fmt(row.get('Close'))} |")

    lines += [
        "",
        "Use this snapshot as the source of truth for exact OHLCV, price-level, "
        "and indicator-value claims. If another tool output conflicts with it, "
        "flag the discrepancy rather than inventing a reconciled number. Do not "
        "claim historical validation, support/resistance bounces, or exact "
        "percentage moves unless directly supported by tool output with concrete "
        "dates and prices.",
    ]
    return "\n".join(lines)
