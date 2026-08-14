"""Tests for hierarchical sentiment storage and rollups."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tradingagents.default_config as default_config
from tradingagents.agents.schemas import SentimentBand
from tradingagents.dataflows.config import set_config
from tradingagents.sentiment.ingest import ingest_ticker
from tradingagents.sentiment.pipeline import run_sentiment_pipeline
from tradingagents.sentiment.ranking import (
    apply_rule_scores,
    compute_rule_score,
    format_ranked_articles_block,
    make_article_id,
    score_articles_with_llm,
)
from tradingagents.sentiment.rollups import (
    aggregate_articles,
    build_hour_summary,
    format_hierarchy_block,
    score_to_band,
    update_hierarchy,
    week_of_month_key,
)
from tradingagents.sentiment.schemas import ArticleScore, ArticleScoreBatch, StoredArticle
from tradingagents.sentiment.store import SentimentStore


def _article(
    *,
    article_id: str = "abc123",
    ticker: str = "BTC-USD",
    source: str = "news",
    title: str = "Bitcoin rallies on ETF inflows",
    summary: str = "BTC-USD gains as spot ETF demand rises.",
    publisher: str = "Reuters",
    hours_ago: float = 2,
    rule_score: float = 0.0,
    importance_score: float | None = None,
    article_sentiment: float | None = 7.5,
    published_at: datetime | None = None,
) -> StoredArticle:
    now = datetime.now(timezone.utc)
    return StoredArticle(
        id=article_id,
        ticker=ticker,
        source=source,  # type: ignore[arg-type]
        title=title,
        summary=summary,
        url=f"https://example.com/{article_id}",
        publisher=publisher,
        published_at=published_at if published_at is not None else now - timedelta(hours=hours_ago),
        ingested_at=now,
        rule_score=rule_score,
        importance_score=importance_score,
        article_sentiment=article_sentiment,
    )


@pytest.fixture
def sentiment_store(tmp_path: Path):
    store_dir = tmp_path / "sentiment"
    store_dir.mkdir()
    cfg = copy.deepcopy(default_config.DEFAULT_CONFIG)
    cfg["sentiment_store_dir"] = str(store_dir)
    cfg["sentiment_db_path"] = str(store_dir)
    set_config(cfg)
    yield store_dir
    set_config(copy.deepcopy(default_config.DEFAULT_CONFIG))


@pytest.mark.unit
class TestArticleId:
    def test_url_based_dedup(self):
        a = make_article_id(source="news", url="https://example.com/story", title="A")
        b = make_article_id(source="news", url="https://example.com/story", title="B")
        assert a == b


@pytest.mark.unit
class TestRuleScoring:
    def test_tier1_publisher_scores_higher(self):
        reuters = _article(publisher="Reuters", article_sentiment=None)
        blog = _article(
            article_id="blog1",
            publisher="random-blog",
            title="Some post",
            article_sentiment=None,
        )
        now = datetime.now(timezone.utc)
        assert compute_rule_score(reuters, now) > compute_rule_score(blog, now)

    def test_apply_rule_scores_mutates(self):
        articles = [_article(rule_score=0.0)]
        apply_rule_scores(articles, datetime.now(timezone.utc))
        assert articles[0].rule_score > 0


@pytest.mark.unit
class TestHierarchyStore:
    def test_save_and_load_book(self, sentiment_store):
        store = SentimentStore(sentiment_store)
        articles = [
            _article(article_id="a1", article_sentiment=8.0),
            _article(article_id="a2", title="ETF flows cool", article_sentiment=4.0),
        ]
        book = update_hierarchy("BTC-USD", articles, store=store)
        assert book.hours
        assert book.days
        assert book.weeks
        assert book.months

        reloaded = store.load_book("BTC-USD")
        assert reloaded.hours
        assert list(reloaded.days.values())[0].score > 0
        path = sentiment_store / "BTC-USD.json"
        assert path.exists()

    def test_hour_rolls_into_day_week_month(self, sentiment_store):
        store = SentimentStore(sentiment_store)
        when = datetime(2026, 7, 14, 18, 0, tzinfo=timezone.utc)
        articles = [_article(article_sentiment=7.0, published_at=when)]
        book = update_hierarchy("BTC-USD", articles, store=store, when=when)
        assert "2026-07-14T18" in book.hours
        assert "2026-07-14" in book.days
        assert week_of_month_key(when) in book.weeks
        assert "2026-07" in book.months

    def test_format_hierarchy_block(self, sentiment_store):
        store = SentimentStore(sentiment_store)
        book = update_hierarchy("BTC-USD", [_article()], store=store)
        block = format_hierarchy_block(book)
        assert "Hierarchical sentiment" in block
        assert "Hours" in block
        assert "Days" in block


@pytest.mark.unit
class TestRollups:
    def test_aggregate_articles(self):
        score, headlines = aggregate_articles([
            _article(article_id="1", article_sentiment=8.0, importance_score=9),
            _article(article_id="2", title="Other", article_sentiment=3.0, importance_score=2),
        ])
        assert score > 5
        assert headlines

    def test_score_to_band(self):
        assert score_to_band(7.0) == SentimentBand.BULLISH
        assert score_to_band(5.0) == SentimentBand.NEUTRAL

    def test_build_hour_summary(self):
        summary = build_hour_summary("BTC-USD", [_article()])
        assert summary.level == "hour"
        assert summary.item_count == 1
        assert summary.band == SentimentBand.BULLISH


@pytest.mark.unit
class TestLlmScoring:
    def test_llm_scoring_in_memory(self, sentiment_store):
        article = _article()
        article.rule_score = 0.9

        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = ArticleScoreBatch(
            scores=[
                ArticleScore(
                    article_id="abc123",
                    importance_score=8.5,
                    relevance_score=9.0,
                    one_line_rationale="Major ETF catalyst",
                )
            ]
        )
        mock_llm.with_structured_output.return_value = mock_structured

        scored = score_articles_with_llm(
            mock_llm, "BTC-USD", [article], store=SentimentStore(sentiment_store)
        )
        assert scored[0].importance_score == 8.5


@pytest.mark.unit
class TestPipelineIntegration:
    def test_ingest_with_mocked_fetchers(self, sentiment_store, monkeypatch):
        now = datetime.now(timezone.utc)

        monkeypatch.setattr(
            "tradingagents.sentiment.ingest._fetch_news_raw",
            lambda ticker, start, end: [{
                "title": "BTC hits new high",
                "summary": "Bitcoin BTC-USD rallies.",
                "link": "https://news.example/btc",
                "publisher": "Reuters",
                "pub_date": now,
            }],
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.ingest.fetch_stocktwits_messages_raw",
            lambda ticker, limit=30: [],
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.ingest.fetch_reddit_posts_raw",
            lambda ticker: [],
        )

        articles = ingest_ticker("BTC-USD", "2026-06-08", store=SentimentStore(sentiment_store))
        assert len(articles) == 1
        assert articles[0].source == "news"

    def test_pipeline_writes_hierarchy_file(self, sentiment_store, monkeypatch):
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.fetch_stocktwits_messages_raw",
            lambda ticker, limit=30: [],
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.fetch_reddit_posts_raw",
            lambda ticker: [],
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.fetch_raw_articles",
            lambda ticker, trade_date, **kwargs: [_article()],
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.compute_contrarian_signals",
            lambda ticker, trade_date, **kwargs: MagicMock(
                retail_extreme_bullish=False,
                retail_extreme_bearish=False,
            ),
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.format_signals_block",
            lambda signals: "<signals stub>",
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.compute_divergence",
            lambda ticker, trade_date, weekly_score: MagicMock(
                divergence_label="mixed",
                weekly_score=weekly_score,
                return_5d_pct=None,
                price_vs_sma50="unknown",
            ),
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.format_divergence_block",
            lambda ctx: "<divergence stub>",
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.backfill_outcomes",
            lambda store, trade_date: 0,
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.update_source_calibration_weights",
            lambda store: 0,
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.persist_divergence_context",
            lambda *args, **kwargs: None,
        )

        result = run_sentiment_pipeline(
            "BTC-USD", "2026-06-08", llm=None, store=SentimentStore(sentiment_store)
        )
        assert "hierarchy_block" in result
        assert "Hierarchical sentiment" in result["hierarchy_block"]
        assert "stocktwits_block" in result
        assert "reddit_block" in result
        assert (sentiment_store / "BTC-USD.json").exists()
        assert result["ranked_count"] >= 1


@pytest.mark.unit
class TestFormatRanked:
    def test_format_ranked_articles_block(self):
        block = format_ranked_articles_block([_article(importance_score=8)])
        assert "Bitcoin rallies" in block
