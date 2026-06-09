"""Sentiment–price divergence from OHLCV and weekly horizon scores."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
from stockstats import wrap

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.stockstats_utils import load_ohlcv
from tradingagents.dataflows.symbol_utils import NoMarketDataError, normalize_symbol
from tradingagents.sentiment.schemas import ContrarianSignals, DivergenceContext, SentimentContextRow
from tradingagents.sentiment.store import SentimentStore

logger = logging.getLogger(__name__)


def _price_metrics(ticker: str, trade_date: str) -> tuple[float | None, float | None, str]:
    """Return (latest_close, return_5d_pct, price_vs_sma50)."""
    try:
        data = load_ohlcv(normalize_symbol(ticker), trade_date)
    except (NoMarketDataError, Exception) as exc:
        logger.debug("OHLCV unavailable for divergence on %s: %s", ticker, exc)
        return None, None, "unknown"

    if data.empty or "Close" not in data.columns:
        return None, None, "unknown"

    data = data.sort_values("Date")
    if len(data) < 2:
        return None, None, "unknown"

    latest = data.iloc[-1]
    close_today = float(latest["Close"])

    idx_5d = max(0, len(data) - 6)
    close_5d = float(data.iloc[idx_5d]["Close"])
    return_5d = None
    if close_5d:
        return_5d = round((close_today - close_5d) / close_5d * 100, 2)

    price_vs_sma50 = "unknown"
    try:
        df = wrap(data.copy())
        df["close_50_sma"]  # trigger stockstats calculation
        sma = df.iloc[-1].get("close_50_sma")
        if sma is not None and not pd.isna(sma):
            sma_val = float(sma)
            if abs(close_today - sma_val) / sma_val < 0.005:
                price_vs_sma50 = "at"
            elif close_today > sma_val:
                price_vs_sma50 = "above"
            else:
                price_vs_sma50 = "below"
    except Exception as exc:
        logger.debug("SMA50 unavailable for %s: %s", ticker, exc)

    return close_today, return_5d, price_vs_sma50


def _classify_divergence(
    weekly_score: float,
    return_5d_pct: float | None,
) -> DivergenceContext["divergence_label"]:
    config = get_config()
    bull_threshold = config.get("sentiment_divergence_bull_threshold", 6.0)
    bear_threshold = config.get("sentiment_divergence_bear_threshold", 4.0)
    move_threshold = config.get("sentiment_price_move_threshold_pct", 1.0)

    if return_5d_pct is None:
        return "insufficient_data"

    if weekly_score >= bull_threshold and return_5d_pct > move_threshold:
        return "aligned_bullish"
    if weekly_score <= bear_threshold and return_5d_pct < -move_threshold:
        return "aligned_bearish"
    if weekly_score >= bull_threshold and return_5d_pct < -move_threshold:
        return "bullish_sentiment_bearish_price"
    if weekly_score <= bear_threshold and return_5d_pct > move_threshold:
        return "bearish_sentiment_bullish_price"
    return "mixed"


def compute_divergence(
    ticker: str,
    trade_date: str,
    weekly_score: float,
) -> DivergenceContext:
    """Compare weekly sentiment score to recent price action."""
    _, return_5d_pct, price_vs_sma50 = _price_metrics(ticker, trade_date)
    label = _classify_divergence(weekly_score, return_5d_pct)
    if return_5d_pct is None and label != "insufficient_data":
        label = "insufficient_data"

    return DivergenceContext(
        ticker=ticker,
        trade_date=trade_date,
        weekly_score=weekly_score,
        return_5d_pct=return_5d_pct,
        price_vs_sma50=price_vs_sma50,  # type: ignore[arg-type]
        divergence_label=label,
    )


def persist_divergence_context(
    ctx: DivergenceContext,
    *,
    daily_score: float | None = None,
    signals: ContrarianSignals | None = None,
    store: SentimentStore | None = None,
) -> None:
    store = store or SentimentStore()
    row = SentimentContextRow(
        ticker=ctx.ticker,
        trade_date=ctx.trade_date,
        weekly_score=ctx.weekly_score,
        daily_score=daily_score,
        return_5d_pct=ctx.return_5d_pct,
        price_vs_sma50=ctx.price_vs_sma50,
        divergence_label=ctx.divergence_label,
        retail_extreme_bullish=signals.retail_extreme_bullish if signals else False,
        retail_extreme_bearish=signals.retail_extreme_bearish if signals else False,
        computed_at=datetime.now(timezone.utc),
    )
    store.upsert_sentiment_context(row)


def format_divergence_block(ctx: DivergenceContext) -> str:
    """Render divergence context for the sentiment analyst prompt."""
    lines = [
        "## Sentiment–price divergence",
        f"Weekly sentiment score: {ctx.weekly_score:.1f}/10",
    ]
    if ctx.return_5d_pct is not None:
        lines.append(f"5-day price return: {ctx.return_5d_pct:+.2f}%")
    else:
        lines.append("5-day price return: unavailable")
    lines.append(f"Price vs 50 SMA: {ctx.price_vs_sma50}")
    lines.append(f"Divergence label: **{ctx.divergence_label}**")

    guidance = {
        "aligned_bullish": "Sentiment and price both bullish — trend confirmation.",
        "aligned_bearish": "Sentiment and price both bearish — trend confirmation.",
        "bullish_sentiment_bearish_price": (
            "Bullish sentiment but falling price — caution; narrative may be ahead of price."
        ),
        "bearish_sentiment_bullish_price": (
            "Bearish sentiment but rising price — potential squeeze or fading pessimism."
        ),
        "mixed": "Sentiment and price not clearly aligned.",
        "insufficient_data": "Insufficient price data for divergence classification.",
    }
    lines.append(guidance.get(ctx.divergence_label, ""))
    return "\n".join(lines)
