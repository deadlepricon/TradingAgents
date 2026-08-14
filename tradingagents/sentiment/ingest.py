"""Fetch and persist articles from news and social sources."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.interface import route_to_vendor
from tradingagents.dataflows.reddit import fetch_reddit_posts_raw
from tradingagents.dataflows.stocktwits import fetch_stocktwits_messages_raw
from tradingagents.dataflows.symbol_utils import normalize_symbol
from tradingagents.dataflows.yfinance_news import fetch_news_articles_raw
from tradingagents.sentiment.ranking import (
    apply_rule_scores,
    compute_rule_score,
    infer_text_sentiment,
    make_article_id,
)
from tradingagents.sentiment.schemas import StoredArticle
from tradingagents.sentiment.store import SentimentStore

logger = logging.getLogger(__name__)


def _seven_days_back(trade_date: str) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")


def _raw_to_article(
    raw: dict,
    *,
    ticker: str,
    source: str,
    ingested_at: datetime,
) -> StoredArticle:
    pub_date = raw.get("pub_date")
    if pub_date and getattr(pub_date, "tzinfo", None) is None:
        pub_date = pub_date.replace(tzinfo=timezone.utc)
    article_id = make_article_id(
        source=source,
        url=raw.get("link") or raw.get("url") or "",
        title=raw.get("title") or "",
        published_at=pub_date,
    )
    article = StoredArticle(
        id=article_id,
        ticker=ticker,
        source=source,  # type: ignore[arg-type]
        title=raw.get("title") or "Untitled",
        summary=raw.get("summary") or "",
        url=raw.get("link") or raw.get("url") or "",
        publisher=raw.get("publisher") or "",
        published_at=pub_date,
        ingested_at=ingested_at,
        engagement=raw.get("engagement") or {},
    )
    # Prefer vendor polarity; otherwise infer from text so hierarchy scores move.
    if raw.get("article_sentiment") is not None:
        article.article_sentiment = raw["article_sentiment"]
    else:
        tag = (article.engagement.get("sentiment_tag")
               or article.engagement.get("av_sentiment_label")
               or "").lower()
        if tag == "bullish":
            article.article_sentiment = 7.0
        elif tag == "bearish":
            article.article_sentiment = 3.0
        else:
            article.article_sentiment = infer_text_sentiment(
                f"{article.title}\n{article.summary}"
            )
    article.rule_score = compute_rule_score(article, ingested_at)
    return article


def _fetch_news_raw(ticker: str, start_date: str, end_date: str) -> list[dict]:
    config = get_config()
    vendor = config.get("data_vendors", {}).get("news_data", "yfinance")
    if vendor == "yfinance":
        yahoo_ticker = normalize_symbol(ticker)
        return fetch_news_articles_raw(yahoo_ticker, start_date, end_date)
    # Alpha Vantage returns JSON string/dict — parse best-effort
    raw = route_to_vendor("get_news", ticker, start_date, end_date)
    return _parse_alpha_vantage_news(raw)


def _parse_alpha_vantage_news(raw: Any) -> list[dict]:
    import json

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw, dict):
        return []
    feed = raw.get("feed") or []
    results = []
    for item in feed:
        if not isinstance(item, dict):
            continue
        pub = None
        time_published = item.get("time_published") or ""
        if len(time_published) >= 8:
            try:
                pub = datetime.strptime(time_published[:8], "%Y%m%d").replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        sentiment_label = (item.get("overall_sentiment_label") or "").lower()
        sentiment_score = item.get("overall_sentiment_score")
        article_sentiment = None
        if sentiment_score is not None:
            try:
                # AV score is roughly -1 to 1; map to 0-10
                article_sentiment = round((float(sentiment_score) + 1) * 5, 2)
            except (TypeError, ValueError):
                pass
        results.append({
            "title": item.get("title") or "",
            "summary": item.get("summary") or "",
            "link": item.get("url") or "",
            "publisher": (item.get("source") or ""),
            "pub_date": pub,
            "engagement": {"av_sentiment_label": sentiment_label},
            "article_sentiment": article_sentiment,
        })
    return results


def fetch_raw_articles(
    ticker: str,
    trade_date: str,
    *,
    stocktwits_raw: Optional[list[dict]] = None,
    reddit_raw: Optional[list[dict]] = None,
) -> list[StoredArticle]:
    """Fetch news + social posts and convert to StoredArticle instances.

    Pass ``stocktwits_raw`` / ``reddit_raw`` to reuse a single upstream fetch
    (pipeline also needs those rows for signals + prompt blocks).
    """
    normalized = normalize_symbol(ticker)
    start_date = _seven_days_back(trade_date)
    ingested_at = datetime.now(timezone.utc)

    articles: list[StoredArticle] = []

    for raw in _fetch_news_raw(normalized, start_date, trade_date):
        a = _raw_to_article(raw, ticker=normalized, source="news", ingested_at=ingested_at)
        articles.append(a)

    st_rows = (
        stocktwits_raw
        if stocktwits_raw is not None
        else fetch_stocktwits_messages_raw(ticker, limit=30)
    )
    for raw in st_rows:
        articles.append(
            _raw_to_article(raw, ticker=normalized, source="stocktwits", ingested_at=ingested_at)
        )

    rd_rows = reddit_raw if reddit_raw is not None else fetch_reddit_posts_raw(ticker)
    for raw in rd_rows:
        articles.append(
            _raw_to_article(raw, ticker=normalized, source="reddit", ingested_at=ingested_at)
        )

    return apply_rule_scores(articles, ingested_at)


def ingest_ticker(
    ticker: str,
    trade_date: str,
    *,
    store: Optional[SentimentStore] = None,
) -> list[StoredArticle]:
    """Fetch and rule-score articles for a ticker (in-memory only).

    ``store`` is accepted for call-site compatibility but articles are not
    written to disk — the hierarchy pipeline persists summaries instead.
    """
    articles = fetch_raw_articles(ticker, trade_date)
    logger.info("Fetched %d articles for %s (ephemeral — not persisted)", len(articles), ticker)
    return articles
