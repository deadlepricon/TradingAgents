"""Tests for sentiment accuracy features (event typing, contrarian, divergence, calibration)."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

import tradingagents.default_config as default_config
from tradingagents.dataflows.config import set_config
from tradingagents.sentiment.calibration import (
    backfill_outcomes,
    get_applied_reliability_weight,
    record_cycle_outcomes,
    update_source_calibration_weights,
)
from tradingagents.sentiment.divergence import compute_divergence, format_divergence_block
from tradingagents.sentiment.ranking import format_ranked_articles_block
from tradingagents.sentiment.rollups import aggregate_articles
from tradingagents.sentiment.schemas import (
    EventType,
    SentimentContextRow,
    SentimentOutcomeRow,
    SourceCalibrationRow,
    StoredArticle,
)
from tradingagents.sentiment.signals import compute_contrarian_signals
from tradingagents.sentiment.store import SentimentStore


def _article(
    *,
    article_id: str = "abc123",
    ticker: str = "AAPL",
    source: str = "news",
    title: str = "Test headline",
    event_type: EventType | None = None,
    importance_score: float | None = 8.0,
    article_sentiment: float = 7.0,
) -> StoredArticle:
    now = datetime.now(timezone.utc)
    return StoredArticle(
        id=article_id,
        ticker=ticker,
        source=source,  # type: ignore[arg-type]
        title=title,
        summary="summary",
        url=f"https://example.com/{article_id}",
        publisher="Reuters",
        published_at=now,
        ingested_at=now,
        importance_score=importance_score,
        article_sentiment=article_sentiment,
        event_type=event_type,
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
class TestEventTyping:
    def test_event_type_persisted_and_shown_in_block(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        article = _article(event_type=EventType.EARNINGS)
        store.upsert_article(article)
        store.update_article_metadata(article.id, event_type=EventType.EARNINGS)

        loaded = store.get_article(article.id)
        assert loaded.event_type == EventType.EARNINGS

        block = format_ranked_articles_block([loaded])
        assert "event=earnings" in block


@pytest.mark.unit
class TestRollupEventWeight:
    def test_earnings_counts_more_than_opinion(self):
        neutral = _article(
            article_id="neutral1",
            event_type=EventType.OTHER,
            importance_score=5.0,
            article_sentiment=5.0,
        )
        earnings = _article(
            article_id="earn1",
            event_type=EventType.EARNINGS,
            importance_score=5.0,
            article_sentiment=7.0,
        )
        opinion = _article(
            article_id="op1",
            event_type=EventType.OPINION,
            importance_score=5.0,
            article_sentiment=7.0,
        )
        earn_score, _ = aggregate_articles([earnings, neutral])
        op_score, _ = aggregate_articles([opinion, neutral])
        assert earn_score > op_score


@pytest.mark.unit
class TestContrarianSignals:
    def test_extreme_bullish_when_90pct_and_sample(self, monkeypatch):
        messages = [
            {"engagement": {"sentiment_tag": "Bullish"}}
            for _ in range(9)
        ] + [{"engagement": {"sentiment_tag": "Bearish"}}]
        monkeypatch.setattr(
            "tradingagents.sentiment.signals.fetch_stocktwits_messages_raw",
            lambda ticker: messages,
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.signals.fetch_reddit_posts_raw",
            lambda ticker: [],
        )
        signals = compute_contrarian_signals("AAPL", "2026-06-08")
        assert signals.retail_extreme_bullish is True
        assert signals.stocktwits_sample_size >= 10

    def test_no_extreme_on_low_sample(self, monkeypatch):
        messages = [
            {"engagement": {"sentiment_tag": "Bullish"}}
            for _ in range(5)
        ]
        monkeypatch.setattr(
            "tradingagents.sentiment.signals.fetch_stocktwits_messages_raw",
            lambda ticker: messages,
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.signals.fetch_reddit_posts_raw",
            lambda ticker: [],
        )
        signals = compute_contrarian_signals("AAPL", "2026-06-08")
        assert signals.retail_extreme_bullish is False


@pytest.mark.unit
class TestDivergence:
    @pytest.mark.parametrize(
        "weekly_score,return_5d,expected",
        [
            (6.5, 2.0, "aligned_bullish"),
            (3.5, -2.0, "aligned_bearish"),
            (6.5, -2.0, "bullish_sentiment_bearish_price"),
            (3.5, 2.0, "bearish_sentiment_bullish_price"),
            (5.0, 0.0, "mixed"),
        ],
    )
    def test_divergence_matrix(self, weekly_score, return_5d, expected):
        with patch(
            "tradingagents.sentiment.divergence._price_metrics",
            return_value=(100.0, return_5d, "above"),
        ):
            ctx = compute_divergence("AAPL", "2026-06-08", weekly_score)
        assert ctx.divergence_label == expected

    def test_insufficient_data_when_ohlcv_missing(self):
        with patch(
            "tradingagents.sentiment.divergence._price_metrics",
            return_value=(None, None, "unknown"),
        ):
            ctx = compute_divergence("AAPL", "2026-06-08", 6.5)
        assert ctx.divergence_label == "insufficient_data"
        assert "insufficient_data" in format_divergence_block(ctx)


@pytest.mark.unit
class TestSentimentContextStore:
    def test_round_trip(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        row = SentimentContextRow(
            ticker="AAPL",
            trade_date="2026-06-08",
            weekly_score=6.2,
            daily_score=5.8,
            return_5d_pct=-1.5,
            price_vs_sma50="below",
            divergence_label="bullish_sentiment_bearish_price",
            retail_extreme_bullish=True,
            retail_extreme_bearish=False,
            computed_at=datetime.now(timezone.utc),
        )
        store.upsert_sentiment_context(row)
        loaded = store.get_sentiment_context("AAPL", "2026-06-08")
        assert loaded is not None
        assert loaded.divergence_label == "bullish_sentiment_bearish_price"
        assert loaded.retail_extreme_bullish is True


@pytest.mark.unit
class TestCalibration:
    def test_record_cycle_outcomes_writes_null_forward_returns(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        store.upsert_sentiment_context(
            SentimentContextRow(
                ticker="AAPL",
                trade_date="2026-06-01",
                weekly_score=6.0,
                daily_score=5.5,
                return_5d_pct=1.0,
                price_vs_sma50="above",
                divergence_label="aligned_bullish",
                retail_extreme_bullish=False,
                retail_extreme_bearish=False,
                computed_at=datetime.now(timezone.utc),
            )
        )

        from hedge_fund.session import CycleResult, SignalResult

        result = CycleResult(
            trade_date="2026-06-01",
            started_at="2026-06-01T10:00:00Z",
            finished_at="2026-06-01T10:05:00Z",
            elapsed_seconds=300,
            signals=[SignalResult(ticker="AAPL", rating="hold", thesis="", asset_type="stock")],
            manager_thesis="",
            manager_market_outlook="",
            orders=[],
            portfolio_before={"total_value": 100000},
            portfolio_after={"total_value": 100000},
        )

        with patch(
            "tradingagents.sentiment.calibration._close_on_or_before",
            return_value=150.0,
        ):
            record_cycle_outcomes(result, store=store)

        outcomes = store.list_outcomes_needing_backfill("2026-06-10")
        assert len(outcomes) == 1
        assert outcomes[0].forward_return_1d is None
        assert outcomes[0].forward_return_5d is None
        assert outcomes[0].price_at_signal == 150.0

    def test_backfill_outcomes(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        store.upsert_sentiment_outcome(
            SentimentOutcomeRow(
                ticker="AAPL",
                trade_date="2026-06-01",
                weekly_score=6.0,
                daily_score=5.5,
                divergence_label="mixed",
                retail_extreme_bullish=False,
                price_at_signal=100.0,
                forward_return_1d=None,
                forward_return_5d=None,
                recorded_at=datetime.now(timezone.utc),
            )
        )

        with patch(
            "tradingagents.sentiment.calibration._forward_return_pct",
            side_effect=lambda ticker, trade_date, horizon, as_of: 1.5 if horizon == 1 else 4.2,
        ):
            count = backfill_outcomes(store, "2026-06-10")

        assert count == 1
        outcomes = store.list_matured_outcomes()
        assert outcomes[0].forward_return_1d == 1.5
        assert outcomes[0].forward_return_5d == 4.2

    def test_shadow_mode_skips_ranking_apply(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        store.upsert_source_calibration(
            SourceCalibrationRow(
                source="news",
                publisher="Reuters",
                asset_type="stock",
                reliability_weight=1.4,
                sample_count=20,
                avg_signed_return=2.0,
                updated_at=datetime.now(timezone.utc),
            )
        )
        assert get_applied_reliability_weight("news", "Reuters", store=store) == 1.0

    def test_calibration_weight_clamped(self, sentiment_db):
        store = SentimentStore(sentiment_db)
        cfg = copy.deepcopy(default_config.DEFAULT_CONFIG)
        cfg["sentiment_calibration_shadow_mode"] = False
        cfg["sentiment_calibration_weight_bounds"] = [0.5, 1.5]
        set_config(cfg)

        store.upsert_sentiment_outcome(
            SentimentOutcomeRow(
                ticker="AAPL",
                trade_date="2026-05-01",
                weekly_score=7.0,
                daily_score=7.0,
                divergence_label="aligned_bullish",
                retail_extreme_bullish=False,
                price_at_signal=100.0,
                forward_return_1d=1.0,
                forward_return_5d=5.0,
                recorded_at=datetime.now(timezone.utc),
            )
        )
        article = _article(
            article_id="cal1",
            article_sentiment=8.0,
            event_type=EventType.EARNINGS,
        )
        store.upsert_article(article)

        with patch(
            "tradingagents.sentiment.calibration._close_on_or_before",
            return_value=100.0,
        ):
            update_source_calibration_weights(store)

        weight = store.get_reliability_weight("news", "Reuters")
        assert 0.5 <= weight <= 1.5

        set_config(copy.deepcopy(default_config.DEFAULT_CONFIG))
