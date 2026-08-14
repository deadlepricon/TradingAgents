"""Regression tests for P0 review fixes (portfolio, monitor, polarity, waves)."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from hedge_fund.portfolio import Portfolio, PortfolioLoadError
from hedge_fund.trade_rules import ForcedExit, PositionPlan
from tradingagents.dataflows.stocktwits import format_stocktwits_raw
from tradingagents.graph.analyst_execution import (
    build_analyst_execution_plan,
    build_analyst_waves,
)
from tradingagents.sentiment.ingest import _raw_to_article
from tradingagents.sentiment.ranking import infer_text_sentiment
from tradingagents.sentiment.rollups import update_hierarchy
from tradingagents.sentiment.schemas import StoredArticle
from tradingagents.sentiment.store import SentimentStore, _period_key_on_or_before


@pytest.mark.unit
class TestFailClosedPortfolioLoad:
    def test_corrupt_json_raises_and_quarantines(self, tmp_path):
        path = tmp_path / "portfolio.json"
        path.write_text("{not-json", encoding="utf-8")
        trades = tmp_path / "trades.jsonl"

        with pytest.raises(PortfolioLoadError):
            Portfolio(path=path, trades_path=trades)

        assert not path.exists()
        quarantined = list(tmp_path.glob("portfolio.json.corrupt.*"))
        assert len(quarantined) == 1

    def test_refuse_save_after_corrupt_flag(self, tmp_path):
        path = tmp_path / "portfolio.json"
        trades = tmp_path / "trades.jsonl"
        port = Portfolio(path=path, trades_path=trades)
        port._load_corrupt = True
        with pytest.raises(PortfolioLoadError):
            port.save()


@pytest.mark.unit
class TestMonitorReentryCooldown:
    def test_monitor_exits_block_reentry_and_audit(self, tmp_path, monkeypatch):
        from hedge_fund import session as session_mod
        from hedge_fund.session import HedgeFundSession

        monkeypatch.setattr(session_mod, "HF_HOME", tmp_path)

        with patch("hedge_fund.session.Watchlist") as watchlist_cls, \
             patch("hedge_fund.session.HedgeFundManager"):
            watchlist_cls.return_value.list.return_value = ["BTC-USD"]
            sess = HedgeFundSession(tickers=["BTC-USD"])

        plan = PositionPlan(
            entry_reason="t",
            rules="",
            stop_loss=50_000.0,
            take_profit=70_000.0,
            rating_at_entry="Buy",
            opened_at="2026-06-05",
            entry_price=60_000.0,
            side="long",
        )
        exit_ = ForcedExit(
            ticker="BTC-USD",
            side="long",
            action="sell",
            price=55_000.0,
            reason="stop_loss",
            plan=plan,
        )
        sess._record_monitor_exits([exit_])

        assert "BTC-USD" in sess._active_reentry_blocked()
        assert sess._pending_monitor_exits == [exit_]
        audit = (tmp_path / "monitor_exits.jsonl").read_text(encoding="utf-8")
        assert "BTC-USD" in audit
        assert "stop_loss" in audit


@pytest.mark.unit
class TestNewsPolarity:
    def test_infer_text_sentiment_bullish_bearish(self):
        assert infer_text_sentiment("Bitcoin rally surge breakout gains") > 5.0
        assert infer_text_sentiment("crash plunge dump selloff") < 5.0
        assert infer_text_sentiment("quiet market update") == 5.0

    def test_raw_to_article_infers_polarity_without_vendor_score(self):
        now = datetime.now(timezone.utc)
        article = _raw_to_article(
            {
                "title": "BTC rally hits new high",
                "summary": "Bullish breakout continues",
                "link": "https://news.example/1",
                "publisher": "Reuters",
                "pub_date": now,
            },
            ticker="BTC-USD",
            source="news",
            ingested_at=now,
        )
        assert article.article_sentiment is not None
        assert article.article_sentiment > 5.0


@pytest.mark.unit
class TestStockTwitsUniqueIds:
    def test_message_urls_are_unique_per_id(self, monkeypatch):
        from tradingagents.dataflows import stocktwits

        def fake_load(ticker, timeout=10.0):
            return "BTC.X", [
                {
                    "id": 101,
                    "created_at": "2026-07-14T12:00:00Z",
                    "user": {"username": "a"},
                    "body": "bull",
                    "entities": {"sentiment": {"basic": "Bullish"}},
                },
                {
                    "id": 102,
                    "created_at": "2026-07-14T12:01:00Z",
                    "user": {"username": "b"},
                    "body": "bear",
                    "entities": {"sentiment": {"basic": "Bearish"}},
                },
            ]

        monkeypatch.setattr(stocktwits, "_load_stocktwits_messages", fake_load)
        rows = stocktwits.fetch_stocktwits_messages_raw("BTC-USD", limit=30)
        urls = [r["url"] for r in rows]
        assert len(urls) == len(set(urls))
        assert "message/101" in urls[0]
        assert "message/102" in urls[1]

    def test_format_stocktwits_raw_empty(self):
        assert "no StockTwits" in format_stocktwits_raw([], "BTC-USD")


@pytest.mark.unit
class TestPublishedAtBucketing:
    def test_articles_bucket_by_publish_hour_not_wall_clock(self, tmp_path):
        store = SentimentStore(tmp_path)
        wall = datetime(2026, 7, 14, 23, tzinfo=timezone.utc)
        morning = datetime(2026, 7, 14, 9, tzinfo=timezone.utc)
        afternoon = datetime(2026, 7, 14, 15, tzinfo=timezone.utc)

        def art(aid: str, pub: datetime, score: float) -> StoredArticle:
            return StoredArticle(
                id=aid,
                ticker="BTC-USD",
                source="news",
                title=aid,
                summary=aid,
                url=f"https://ex/{aid}",
                publisher="R",
                published_at=pub,
                ingested_at=wall,
                article_sentiment=score,
                rule_score=0.5,
            )

        book = update_hierarchy(
            "BTC-USD",
            [art("m", morning, 8.0), art("a", afternoon, 3.0)],
            store=store,
            when=wall,
        )
        assert "2026-07-14T09" in book.hours
        assert "2026-07-14T15" in book.hours
        assert "2026-07-14T23" not in book.hours


@pytest.mark.unit
class TestListHorizonsWeekKeys:
    def test_week_key_on_or_before_uses_week_end_day(self):
        # W1 starts day 1; trade_date July 3 should include W1
        assert _period_key_on_or_before("2026-07-W1", "2026-07-03", "week") is True
        # W2 starts day 8; trade_date July 10 should include W2
        assert _period_key_on_or_before("2026-07-W2", "2026-07-10", "week") is True
        # W3 starts day 15; July 10 should NOT include W3
        assert _period_key_on_or_before("2026-07-W3", "2026-07-10", "week") is False

    def test_list_horizons_picks_latest_eligible_week(self, tmp_path):
        store = SentimentStore(tmp_path)
        book = store.load_book("BTC-USD")
        from tradingagents.agents.schemas import SentimentBand
        from tradingagents.sentiment.schemas import PeriodSummary

        now = datetime.now(timezone.utc)
        for key, score in (("2026-07-W1", 6.0), ("2026-07-W2", 7.0), ("2026-07-W3", 8.0)):
            book.weeks[key] = PeriodSummary(
                level="week",
                key=key,
                score=score,
                band=SentimentBand.NEUTRAL,
                confidence="low",
                summary=key,
                item_count=1,
                updated_at=now,
            )
        store.save_book(book)

        horizons = store.list_horizons("BTC-USD", "2026-07-10")
        weekly = next(h for h in horizons if h.horizon == "weekly")
        assert weekly.overall_score == pytest.approx(7.0)


@pytest.mark.unit
class TestSocialFetchedOnce:
    def test_pipeline_passes_shared_social_rows(self, tmp_path, monkeypatch):
        from tradingagents.sentiment.pipeline import run_sentiment_pipeline

        calls = {"st": 0, "rd": 0}

        def fake_st(ticker, limit=30):
            calls["st"] += 1
            return [{
                "title": "@u: hi",
                "summary": "hi",
                "url": "https://stocktwits.com/x/message/1",
                "publisher": "StockTwits",
                "pub_date": datetime.now(timezone.utc),
                "engagement": {"sentiment_tag": "Bullish", "username": "u"},
            }]

        def fake_rd(ticker):
            calls["rd"] += 1
            return []

        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.fetch_stocktwits_messages_raw", fake_st
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.fetch_reddit_posts_raw", fake_rd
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
            "tradingagents.sentiment.pipeline.compute_divergence",
            lambda *a, **k: MagicMock(
                divergence_label="mixed",
                weekly_score=5.0,
                return_5d_pct=None,
                price_vs_sma50="unknown",
            ),
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.format_divergence_block",
            lambda ctx: "<div>",
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.pipeline.persist_divergence_context",
            lambda *a, **k: None,
        )
        monkeypatch.setattr(
            "tradingagents.sentiment.ingest._fetch_news_raw",
            lambda *a, **k: [],
        )

        result = run_sentiment_pipeline(
            "BTC-USD", "2026-07-14", llm=None, store=SentimentStore(tmp_path)
        )
        assert calls["st"] == 1
        assert calls["rd"] == 1
        assert "Bullish" in result["stocktwits_block"]


@pytest.mark.unit
class TestMarketAheadOfSentimentWaves:
    def test_no_social_keeps_single_wave_at_limit_4(self):
        plan = build_analyst_execution_plan(
            ["market", "news", "fundamentals"], concurrency_limit=4
        )
        waves = build_analyst_waves(plan)
        assert [[s.key for s in w] for w in waves] == [
            ["market", "news", "fundamentals"]
        ]
