"""Orchestrate fetch → score → hierarchical rollup for one ticker."""

from __future__ import annotations

import logging
from typing import Any, Optional

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.reddit import fetch_reddit_posts_raw, format_reddit_raw
from tradingagents.dataflows.stocktwits import (
    fetch_stocktwits_messages_raw,
    format_stocktwits_raw,
)
from tradingagents.dataflows.symbol_utils import normalize_symbol
from tradingagents.sentiment.calibration import backfill_outcomes, update_source_calibration_weights
from tradingagents.sentiment.divergence import (
    compute_divergence,
    format_divergence_block,
    persist_divergence_context,
)
from tradingagents.sentiment.ingest import fetch_raw_articles
from tradingagents.sentiment.ranking import (
    format_ranked_articles_block,
    score_articles_with_llm,
)
from tradingagents.sentiment.rollups import (
    book_to_horizons,
    format_hierarchy_block,
    update_hierarchy,
)
from tradingagents.sentiment.signals import compute_contrarian_signals, format_signals_block
from tradingagents.sentiment.store import SentimentStore

logger = logging.getLogger(__name__)


def run_sentiment_pipeline(
    ticker: str,
    trade_date: str,
    llm: Any = None,
    *,
    store: Optional[SentimentStore] = None,
) -> dict:
    """Fetch live sources, score in-memory, update hierarchy file, return prompt blocks."""
    config = get_config()
    store = store or SentimentStore()
    normalized = normalize_symbol(ticker)

    backfilled = backfill_outcomes(store, trade_date)
    if backfilled:
        logger.debug("Backfilled forward returns for %d sentiment outcomes", backfilled)
    update_source_calibration_weights(store)

    # One social fetch shared by signals, ingest, and analyst prompt blocks.
    stocktwits_raw = fetch_stocktwits_messages_raw(normalized, limit=30)
    reddit_raw = fetch_reddit_posts_raw(normalized)

    signals = compute_contrarian_signals(
        normalized,
        trade_date,
        stocktwits_raw=stocktwits_raw,
        reddit_raw=reddit_raw,
    )

    # Articles stay in memory only — hierarchy file stores summaries.
    articles = fetch_raw_articles(
        normalized,
        trade_date,
        stocktwits_raw=stocktwits_raw,
        reddit_raw=reddit_raw,
    )
    articles.sort(key=lambda a: a.rule_score, reverse=True)
    top_n = config.get("sentiment_llm_top_n", 15)
    candidates = articles[:top_n]

    if llm is not None and candidates:
        score_articles_with_llm(llm, normalized, candidates, store=store)

    book = update_hierarchy(normalized, articles, store=store)
    horizons = book_to_horizons(normalized, book, trade_date)

    weekly_score = 5.0
    daily_score = None
    for h in horizons:
        if h.horizon == "weekly":
            weekly_score = h.overall_score
        elif h.horizon == "daily":
            daily_score = h.overall_score

    divergence = compute_divergence(normalized, trade_date, weekly_score)
    persist_divergence_context(
        divergence,
        daily_score=daily_score,
        signals=signals,
        store=store,
    )

    ranked = sorted(
        articles,
        key=lambda a: (a.importance_score or 0) * 0.6 + a.rule_score * 10 * 0.4,
        reverse=True,
    )[:top_n]

    hierarchy_block = format_hierarchy_block(book)
    stocktwits_block = format_stocktwits_raw(stocktwits_raw, normalized)
    reddit_block = format_reddit_raw(reddit_raw, normalized)
    logger.info(
        "Sentiment hierarchy for %s: %d hours, %d days, %d weeks, %d months",
        normalized,
        len(book.hours),
        len(book.days),
        len(book.weeks),
        len(book.months),
    )

    return {
        "hierarchy_block": hierarchy_block,
        "horizon_block": hierarchy_block,  # alias for older callers
        "ranked_articles_block": format_ranked_articles_block(ranked),
        "signals_block": format_signals_block(signals),
        "divergence_block": format_divergence_block(divergence),
        "stocktwits_block": stocktwits_block,
        "reddit_block": reddit_block,
        "signals": signals,
        "divergence": divergence,
        "ranked_count": len(ranked),
        "horizons": horizons,
        "book": book,
    }
