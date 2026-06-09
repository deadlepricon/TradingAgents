"""Orchestrate ingest → rank → rollup for one ticker."""

from __future__ import annotations

import logging
from typing import Any, Optional

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.symbol_utils import normalize_symbol
from tradingagents.sentiment.calibration import backfill_outcomes, update_source_calibration_weights
from tradingagents.sentiment.divergence import (
    compute_divergence,
    format_divergence_block,
    persist_divergence_context,
)
from tradingagents.sentiment.ingest import ingest_ticker
from tradingagents.sentiment.ranking import (
    format_ranked_articles_block,
    score_articles_with_llm,
)
from tradingagents.sentiment.rollups import compute_all_horizons, format_horizon_block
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
    """Ingest articles, LLM-score top N, compute rollups, return prompt blocks."""
    config = get_config()
    store = store or SentimentStore()
    normalized = normalize_symbol(ticker)

    backfilled = backfill_outcomes(store, trade_date)
    if backfilled:
        logger.debug("Backfilled forward returns for %d sentiment outcomes", backfilled)
    update_source_calibration_weights(store)

    signals = compute_contrarian_signals(normalized, trade_date)

    ingest_ticker(normalized, trade_date, store=store)

    top_n = config.get("sentiment_llm_top_n", 15)
    articles = store.list_articles_for_ticker(
        normalized,
        since=_seven_days_back(trade_date),
        until=trade_date,
        limit=top_n * 2,
    )
    articles.sort(key=lambda a: a.rule_score, reverse=True)
    candidates = articles[:top_n]

    if llm is not None:
        score_articles_with_llm(llm, normalized, candidates, store=store)

    ranked = store.get_top_ranked_articles(
        normalized,
        days=7,
        limit=top_n,
        reference_date=trade_date,
    )
    horizons = compute_all_horizons(normalized, trade_date, store=store)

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

    retention = config.get("sentiment_retention_days", 365)
    if retention:
        pruned = store.prune_old_articles(retention)
        if pruned:
            logger.debug("Pruned %d old sentiment articles", pruned)

    return {
        "ranked_articles_block": format_ranked_articles_block(ranked),
        "horizon_block": format_horizon_block(horizons),
        "signals_block": format_signals_block(signals),
        "divergence_block": format_divergence_block(divergence),
        "signals": signals,
        "divergence": divergence,
        "ranked_count": len(ranked),
        "horizons": horizons,
    }


def _seven_days_back(trade_date: str) -> str:
    from datetime import datetime, timedelta

    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")
