"""Compute daily/weekly/monthly/quarterly sentiment rollups."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from tradingagents.agents.schemas import SentimentBand
from tradingagents.dataflows.config import get_config
from tradingagents.sentiment.schemas import HorizonSentiment, StoredArticle
from tradingagents.sentiment.store import SentimentStore

_HORIZON_DAYS = {
    "daily": 1,
    "weekly": 7,
    "monthly": 30,
    "quarterly": 90,
}

EVENT_WEIGHT = {
    "earnings": 1.3,
    "macro": 1.2,
    "regulatory": 1.2,
    "product": 1.1,
    "rumor": 0.8,
    "opinion": 0.6,
    "other": 1.0,
}


def score_to_band(score: float) -> SentimentBand:
    if score >= 6.5:
        return SentimentBand.BULLISH
    if score >= 5.5:
        return SentimentBand.MILDLY_BULLISH
    if score >= 4.5:
        return SentimentBand.NEUTRAL
    if score >= 3.5:
        return SentimentBand.MILDLY_BEARISH
    return SentimentBand.BEARISH


def _article_weight(article: StoredArticle) -> float:
    base = max(0.1, article.importance_score) if article.importance_score is not None else max(0.1, article.rule_score * 10)
    event_key = article.event_type.value if article.event_type else "other"
    return base * EVENT_WEIGHT.get(event_key, 1.0)


def _article_sentiment_value(article: StoredArticle) -> float:
    if article.article_sentiment is not None:
        return article.article_sentiment
    engagement = article.engagement or {}
    tag = (engagement.get("sentiment_tag") or engagement.get("av_sentiment_label") or "").lower()
    if tag == "bullish":
        return 7.0
    if tag == "bearish":
        return 3.0
    # Neutral default for news without explicit sentiment
    return 5.0


def _compute_confidence(articles: list[StoredArticle]) -> Literal["low", "medium", "high"]:
    if len(articles) < 3:
        return "low"
    sources = {a.source for a in articles}
    if len(articles) >= 10 and len(sources) >= 2:
        return "high"
    if len(articles) >= 5:
        return "medium"
    return "low"


def aggregate_articles(
    articles: list[StoredArticle],
) -> tuple[float, list[str]]:
    """Weighted mean sentiment score and top article ids."""
    if not articles:
        return 5.0, []
    weighted_sum = 0.0
    weight_total = 0.0
    ranked = sorted(
        articles,
        key=lambda a: _article_weight(a) * _article_sentiment_value(a),
        reverse=True,
    )
    for article in articles:
        w = _article_weight(article)
        weighted_sum += _article_sentiment_value(article) * w
        weight_total += w
    score = weighted_sum / weight_total if weight_total else 5.0
    top_ids = [a.id for a in ranked[:5]]
    return round(score, 2), top_ids


def compute_horizon_sentiment(
    ticker: str,
    horizon: Literal["daily", "weekly", "monthly", "quarterly"],
    period_end_date: str,
    *,
    store: Optional[SentimentStore] = None,
) -> HorizonSentiment:
    store = store or SentimentStore()
    days = _HORIZON_DAYS[horizon]
    end_dt = datetime.strptime(period_end_date, "%Y-%m-%d")
    start_dt = end_dt - timedelta(days=days - 1)
    start_str = start_dt.strftime("%Y-%m-%d")

    articles = store.list_articles_for_ticker(
        ticker,
        since=start_str,
        until=period_end_date,
    )
    score, top_ids = aggregate_articles(articles)
    band = score_to_band(score)
    sources = {a.source for a in articles}

    # Trend vs prior period
    prior_end = (end_dt - timedelta(days=days)).strftime("%Y-%m-%d")
    prior_start = (end_dt - timedelta(days=2 * days - 1)).strftime("%Y-%m-%d")
    prior_articles = store.list_articles_for_ticker(
        ticker, since=prior_start, until=prior_end
    )
    prior_score, _ = aggregate_articles(prior_articles)
    trend = round(score - prior_score, 2) if prior_articles else None

    return HorizonSentiment(
        ticker=ticker,
        horizon=horizon,
        period_end_date=period_end_date,
        overall_score=score,
        overall_band=band,
        confidence=_compute_confidence(articles),
        article_count=len(articles),
        source_diversity=len(sources),
        trend_vs_prior=trend,
        top_article_ids=top_ids,
        computed_at=datetime.now(timezone.utc),
    )


def compute_all_horizons(
    ticker: str,
    period_end_date: str,
    *,
    store: Optional[SentimentStore] = None,
) -> list[HorizonSentiment]:
    config = get_config()
    horizons = config.get("sentiment_horizons") or ["daily", "weekly", "monthly", "quarterly"]
    store = store or SentimentStore()
    results = []
    for h in horizons:
        hs = compute_horizon_sentiment(ticker, h, period_end_date, store=store)
        store.upsert_horizon(hs)
        results.append(hs)
    return results


def format_horizon_block(horizons: list[HorizonSentiment]) -> str:
    """Render horizon rollups for the sentiment analyst prompt."""
    if not horizons:
        return "<no horizon sentiment data available>"
    lines = ["## Multi-horizon sentiment context"]
    for h in horizons:
        trend = ""
        if h.trend_vs_prior is not None:
            arrow = "↑" if h.trend_vs_prior > 0.1 else "↓" if h.trend_vs_prior < -0.1 else "→"
            trend = f" · trend vs prior {arrow} ({h.trend_vs_prior:+.2f})"
        lines.append(
            f"- **{h.horizon.capitalize()}** (ending {h.period_end_date}): "
            f"**{h.overall_band.value}** {h.overall_score:.1f}/10 "
            f"· {h.article_count} articles · confidence {h.confidence}{trend}"
        )
    return "\n".join(lines)
