"""Tests for persistent sentiment storage, ranking, and rollups."""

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
    compute_horizon_sentiment,
    format_horizon_block,
    score_to_band,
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
        published_at=now - timedelta(hours=hours_ago),
        ingested_at=now,
        rule_score=rule_score,
        importance_score=importance_score,
        article_sentiment=article_sentiment,
    )


@pytest.fixture
def sentiment_db(tmp_path: Path):
    db_path = tmp_path / "sentiment.db"
    cfg = copy.deepcopy(default_config.DEFAULT_CONFIG)
    cfg["sentiment_db_path"] = str(db_path)
    set_config(cfg)
    yield db_path
    set_config(copy.deepcopy(default_config.DEFAULT_CONFIG))


@pytest.mark.unit
class TestArticleId:
    def test_url_based_dedup(self):
        a = make_article_id(source="news", url="https://example.com/story", title="A")
        b = make_article_id(source="news", url="https://example.com/story", title="B")
        assert a == b

    def test_fallback_key_differs(self):
        a = make_article_id(source="reddit", title="Post A")
        b = make_article_id(source="reddit", title="Post B")
        assert a != b


@pytest.mark.unit
class TestRuleRanking:
    def test_recent_tier1_news_ranks_higher(self):
        recent = _article(publisher="Reuters", hours_ago=1)
        old = _article(
            article_id="old1",
            publisher="Unknown Blog",
            hours_ago=120,
            title="Old mention of crypto",
            summary="tangential",
        )
        recent.rule_score = compute_rule_score(recent)
        old.rule_score = compute_rule_score(old)
        assert recent.rule_score > old.rule_score

    def test_apply_rule_scores_sorts_descending(self):
        articles = [
            _article(article_id="a", hours_ago=100),
            _article(article_id="b", hours_ago=1, publisher="Bloomberg"),
        ]
        ranked = apply_rule_scores(articles)
        assert ranked[0].id == "b"


@pytest.mark.unit
class TestSentimentStore:
    def test_upsert_and_retrieve(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        article = _article()
        article.rule_score = 0.8
        store.upsert_article(article)

        loaded = store.get_article("abc123")
        assert loaded is not None
        assert loaded.title == article.title
        assert loaded.rule_score == 0.8

    def test_upsert_preserves_existing_llm_scores(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        article = _article()
        article.importance_score = 8.0
        article.relevance_score = 9.0
        store.upsert_article(article)

        updated = _article()
        updated.rule_score = 0.9
        store.upsert_article(updated)

        loaded = store.get_article("abc123")
        assert loaded.importance_score == 8.0
        assert loaded.relevance_score == 9.0

    def test_horizon_round_trip(self, sentiment_db):
        from tradingagents.sentiment.schemas import HorizonSentiment

        store = SentimentStore(sentiment_db)
        hs = HorizonSentiment(
            ticker="BTC-USD",
            horizon="weekly",
            period_end_date="2026-06-08",
            overall_score=6.2,
            overall_band=SentimentBand.MILDLY_BULLISH,
            confidence="medium",
            article_count=12,
            source_diversity=3,
            trend_vs_prior=0.4,
            top_article_ids=["a1", "a2"],
            computed_at=datetime.now(timezone.utc),
        )
        store.upsert_horizon(hs)
        loaded = store.get_horizon("BTC-USD", "weekly", "2026-06-08")
        assert loaded is not None
        assert loaded.overall_score == 6.2
        assert loaded.overall_band == SentimentBand.MILDLY_BULLISH


@pytest.mark.unit
class TestRollups:
    def test_score_to_band_mapping(self):
        assert score_to_band(7.0) == SentimentBand.BULLISH
        assert score_to_band(5.0) == SentimentBand.NEUTRAL
        assert score_to_band(2.0) == SentimentBand.BEARISH

    def test_aggregate_weighted_by_importance(self):
        high = _article(article_id="h", importance_score=9.0, article_sentiment=8.0)
        low = _article(article_id="l", importance_score=2.0, article_sentiment=2.0)
        score, top_ids = aggregate_articles([high, low])
        assert score > 5.0
        assert top_ids[0] == "h"

    def test_compute_horizon_sentiment(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        ref = datetime(2026, 6, 8, 12, 0, tzinfo=timezone.utc)
        for i in range(5):
            a = _article(article_id=f"id{i}", hours_ago=i * 2)
            a.published_at = ref - timedelta(hours=i * 2)
            a.rule_score = 0.7
            a.importance_score = 7.0
            store.upsert_article(a)

        hs = compute_horizon_sentiment(
            "BTC-USD", "weekly", "2026-06-08", store=store
        )
        assert hs.article_count == 5
        assert hs.overall_score > 0
        assert hs.confidence in ("low", "medium", "high")

    def test_format_horizon_block(self):
        from tradingagents.sentiment.schemas import HorizonSentiment

        block = format_horizon_block([
            HorizonSentiment(
                ticker="EURUSD=X",
                horizon="monthly",
                period_end_date="2026-06-08",
                overall_score=4.8,
                overall_band=SentimentBand.NEUTRAL,
                confidence="medium",
                article_count=20,
                source_diversity=2,
                trend_vs_prior=-0.3,
                computed_at=datetime.now(timezone.utc),
            )
        ])
        assert "Multi-horizon" in block
        assert "Monthly" in block
        assert "4.8" in block


@pytest.mark.unit
class TestLlmScoring:
    def test_llm_scoring_updates_store(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        article = _article()
        article.rule_score = 0.9
        store.upsert_article(article)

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

        scored = score_articles_with_llm(mock_llm, "BTC-USD", [article], store=store)
        assert scored[0].importance_score == 8.5
        loaded = store.get_article("abc123")
        assert loaded.importance_score == 8.5


@pytest.mark.unit
class TestPipelineIntegration:
    def test_ingest_with_mocked_fetchers(self, sentiment_db, monkeypatch):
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

        articles = ingest_ticker("BTC-USD", "2026-06-08", store=SentimentStore(sentiment_db))
        assert len(articles) == 1
        assert articles[0].source == "news"

    def test_pipeline_returns_prompt_blocks(self, sentiment_db, monkeypatch):
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.ingest_ticker",
            lambda ticker, trade_date, store=None: [_article()],
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.compute_contrarian_signals",
            lambda ticker, trade_date: MagicMock(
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
            "tradingagents.sentiment.pipeline.persist_divergence_context",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.backfill_outcomes",
            lambda store, as_of_date: 0,
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.update_source_calibration_weights",
            lambda store: 0,
        )

        result = run_sentiment_pipeline("BTC-USD", "2026-06-08", llm=None, store=SentimentStore(sentiment_db))
        assert "ranked_articles_block" in result
        assert "horizon_block" in result
        assert "signals_block" in result
        assert "divergence_block" in result
        assert "Ranked articles" in result["ranked_articles_block"] or "<no ranked" in result["ranked_articles_block"]

    def test_format_ranked_articles_block(self):
        block = format_ranked_articles_block([_article(importance_score=8.0)])
        assert "Bitcoin rallies" in block
        assert "importance=8.0" in block
