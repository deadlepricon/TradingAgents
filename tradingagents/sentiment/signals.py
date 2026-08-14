"""Contrarian retail-extreme detection from live social feeds."""

from __future__ import annotations

from typing import Optional

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.reddit import fetch_reddit_posts_raw
from tradingagents.dataflows.stocktwits import fetch_stocktwits_messages_raw
from tradingagents.sentiment.schemas import ContrarianSignals


def compute_contrarian_signals(
    ticker: str,
    trade_date: str,
    *,
    stocktwits_raw: Optional[list[dict]] = None,
    reddit_raw: Optional[list[dict]] = None,
) -> ContrarianSignals:
    """Detect retail sentiment extremes and Reddit attention spikes.

    Pass pre-fetched social rows to avoid a second HTTP round-trip when the
    sentiment pipeline already loaded StockTwits / Reddit for ingest.
    """
    config = get_config()
    bull_threshold = config.get("sentiment_extreme_bull_pct", 85)
    bear_threshold = config.get("sentiment_extreme_bear_pct", 85)
    reddit_threshold = config.get("sentiment_reddit_score_threshold", 200)
    min_sample = config.get("sentiment_stocktwits_min_sample", 10)

    messages = (
        stocktwits_raw
        if stocktwits_raw is not None
        else fetch_stocktwits_messages_raw(ticker)
    )
    bullish = bearish = 0
    for msg in messages:
        tag = ((msg.get("engagement") or {}).get("sentiment_tag") or "").lower()
        if tag == "bullish":
            bullish += 1
        elif tag == "bearish":
            bearish += 1
    labeled = bullish + bearish
    total = len(messages)
    sample_size = labeled if labeled else total

    bull_pct: int | None = None
    bear_pct: int | None = None
    if labeled:
        bull_pct = round(100 * bullish / labeled)
        bear_pct = round(100 * bearish / labeled)

    extreme_bull = (
        bull_pct is not None
        and sample_size >= min_sample
        and bull_pct >= bull_threshold
    )
    extreme_bear = (
        bear_pct is not None
        and sample_size >= min_sample
        and bear_pct >= bear_threshold
    )

    reddit_posts = (
        reddit_raw if reddit_raw is not None else fetch_reddit_posts_raw(ticker)
    )
    reddit_scores = [
        (p.get("engagement") or {}).get("score")
        for p in reddit_posts
        if (p.get("engagement") or {}).get("score") is not None
    ]
    top_score = max(reddit_scores) if reddit_scores else None
    attention_spike = top_score is not None and top_score >= reddit_threshold

    return ContrarianSignals(
        ticker=ticker,
        trade_date=trade_date,
        stocktwits_bull_pct=bull_pct,
        stocktwits_bear_pct=bear_pct,
        stocktwits_sample_size=sample_size,
        retail_extreme_bullish=extreme_bull,
        retail_extreme_bearish=extreme_bear,
        reddit_attention_spike=attention_spike,
        reddit_top_score=top_score,
    )


def format_signals_block(signals: ContrarianSignals) -> str:
    """Render contrarian signals for the sentiment analyst prompt."""
    lines = [
        "## Contrarian / retail extreme signals",
        f"StockTwits sample: {signals.stocktwits_sample_size} labeled messages",
    ]
    if signals.stocktwits_bull_pct is not None:
        lines.append(
            f"Bullish: {signals.stocktwits_bull_pct}% · "
            f"Bearish: {signals.stocktwits_bear_pct}%"
        )
    else:
        lines.append("StockTwits sentiment labels: insufficient labeled sample")

    flags = []
    if signals.retail_extreme_bullish:
        flags.append("retail_extreme_bullish")
    if signals.retail_extreme_bearish:
        flags.append("retail_extreme_bearish")
    if signals.reddit_attention_spike:
        flags.append(
            f"reddit_attention_spike (top score={signals.reddit_top_score})"
        )

    if flags:
        lines.append("Flags: " + ", ".join(flags))
    else:
        lines.append("Flags: none")

    lines.append(
        "Note: Retail extremes often indicate crowded positioning. "
        "Flag as contrarian risk — not automatic fade or follow."
    )
    return "\n".join(lines)
