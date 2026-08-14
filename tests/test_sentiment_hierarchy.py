"""Focused tests for hierarchical sentiment (hour → day → week → month).

These cover the durable JSON book behavior that replaces the old article DB.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import tradingagents.default_config as default_config
from tradingagents.agents.schemas import SentimentBand
from tradingagents.dataflows.config import set_config
from tradingagents.sentiment.rollups import (
    update_hierarchy,
    week_of_month_key,
)
from tradingagents.sentiment.schemas import PeriodSummary, StoredArticle, TickerSentimentBook
from tradingagents.sentiment.store import (
    MAX_DAYS,
    MAX_HOURS,
    MAX_MONTHS,
    MAX_WEEKS,
    SentimentStore,
)


def _article(
    *,
    article_id: str = "a1",
    title: str = "BTC moves",
    article_sentiment: float = 7.0,
    source: str = "news",
    published_at: datetime | None = None,
) -> StoredArticle:
    now = datetime.now(timezone.utc)
    return StoredArticle(
        id=article_id,
        ticker="BTC-USD",
        source=source,  # type: ignore[arg-type]
        title=title,
        summary=title,
        url=f"https://example.com/{article_id}",
        publisher="Reuters",
        # None → update_hierarchy buckets by the explicit ``when=`` argument.
        published_at=published_at,
        ingested_at=now,
        article_sentiment=article_sentiment,
        rule_score=0.8,
    )


def _period(level: str, key: str, score: float = 5.0) -> PeriodSummary:
    return PeriodSummary(
        level=level,  # type: ignore[arg-type]
        key=key,
        score=score,
        band=SentimentBand.NEUTRAL,
        confidence="low",
        summary=f"{level} {key} = {score}",
        item_count=1,
        updated_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def store_dir(tmp_path: Path):
    root = tmp_path / "sentiment"
    root.mkdir()
    cfg = copy.deepcopy(default_config.DEFAULT_CONFIG)
    cfg["sentiment_store_dir"] = str(root)
    cfg["sentiment_db_path"] = str(root)
    set_config(cfg)
    yield root
    set_config(copy.deepcopy(default_config.DEFAULT_CONFIG))


@pytest.mark.unit
class TestMultiHourDayRollup:
    def test_multiple_hours_merge_into_one_day(self, store_dir):
        store = SentimentStore(store_dir)
        day = datetime(2026, 7, 14, tzinfo=timezone.utc)

        update_hierarchy(
            "BTC-USD",
            [_article(article_id="h10", article_sentiment=8.0, title="Morning pump")],
            store=store,
            when=day.replace(hour=10),
        )
        book = update_hierarchy(
            "BTC-USD",
            [_article(article_id="h15", article_sentiment=4.0, title="Afternoon fade")],
            store=store,
            when=day.replace(hour=15),
        )

        assert "2026-07-14T10" in book.hours
        assert "2026-07-14T15" in book.hours
        assert "2026-07-14" in book.days
        day_summary = book.days["2026-07-14"]
        # Weighted blend of 8.0 and 4.0 → around 6.0
        assert 5.5 <= day_summary.score <= 6.5
        assert day_summary.item_count == 2
        assert day_summary.level == "day"

    def test_same_hour_rerun_overwrites_slot(self, store_dir):
        store = SentimentStore(store_dir)
        when = datetime(2026, 7, 14, 12, tzinfo=timezone.utc)

        update_hierarchy(
            "BTC-USD",
            [_article(article_id="1", article_sentiment=9.0)],
            store=store,
            when=when,
        )
        book = update_hierarchy(
            "BTC-USD",
            [_article(article_id="2", article_sentiment=3.0, title="Reversal")],
            store=store,
            when=when,
        )

        assert len([k for k in book.hours if k.startswith("2026-07-14T12")]) == 1
        assert book.hours["2026-07-14T12"].score == pytest.approx(3.0)


@pytest.mark.unit
class TestWeekOfMonthBoundaries:
    @pytest.mark.parametrize(
        "day,expected_week",
        [
            (1, "2026-07-W1"),
            (7, "2026-07-W1"),
            (8, "2026-07-W2"),
            (14, "2026-07-W2"),
            (15, "2026-07-W3"),
            (21, "2026-07-W3"),
            (22, "2026-07-W4"),
            (28, "2026-07-W4"),
            (29, "2026-07-W5"),
            (31, "2026-07-W5"),
        ],
    )
    def test_week_slots(self, day, expected_week):
        dt = datetime(2026, 7, day, 12, tzinfo=timezone.utc)
        assert week_of_month_key(dt) == expected_week

    def test_days_in_same_week_slot_merge(self, store_dir):
        store = SentimentStore(store_dir)
        # July 1 and July 6 are both W1
        update_hierarchy(
            "BTC-USD",
            [_article(article_id="d1", article_sentiment=8.0)],
            store=store,
            when=datetime(2026, 7, 1, 12, tzinfo=timezone.utc),
        )
        book = update_hierarchy(
            "BTC-USD",
            [_article(article_id="d6", article_sentiment=4.0)],
            store=store,
            when=datetime(2026, 7, 6, 12, tzinfo=timezone.utc),
        )

        assert "2026-07-W1" in book.weeks
        week = book.weeks["2026-07-W1"]
        assert week.item_count == 2
        assert "2026-07-01" in book.days
        assert "2026-07-06" in book.days

    def test_different_week_slots_stay_separate(self, store_dir):
        store = SentimentStore(store_dir)
        update_hierarchy(
            "BTC-USD",
            [_article(article_id="w1")],
            store=store,
            when=datetime(2026, 7, 3, 12, tzinfo=timezone.utc),
        )
        book = update_hierarchy(
            "BTC-USD",
            [_article(article_id="w2")],
            store=store,
            when=datetime(2026, 7, 10, 12, tzinfo=timezone.utc),
        )
        assert "2026-07-W1" in book.weeks
        assert "2026-07-W2" in book.weeks
        assert "2026-07" in book.months


@pytest.mark.unit
class TestRetentionCaps:
    def test_hours_trimmed_to_max(self, store_dir):
        store = SentimentStore(store_dir)
        book = TickerSentimentBook(ticker="BTC-USD")
        base = datetime(2026, 6, 1, 0, tzinfo=timezone.utc)
        for i in range(MAX_HOURS + 10):
            when = base + timedelta(hours=i)
            key = when.strftime("%Y-%m-%dT%H")
            book.hours[key] = _period("hour", key, score=5.0 + (i % 3) * 0.1)

        store.save_book(book)
        reloaded = store.load_book("BTC-USD")
        assert len(reloaded.hours) == MAX_HOURS
        # Keeps the newest keys
        assert max(reloaded.hours) == (base + timedelta(hours=MAX_HOURS + 9)).strftime("%Y-%m-%dT%H")

    def test_days_weeks_months_trimmed(self, store_dir):
        store = SentimentStore(store_dir)
        book = TickerSentimentBook(ticker="ETH-USD")

        for i in range(MAX_DAYS + 5):
            key = (datetime(2026, 1, 1) + timedelta(days=i)).strftime("%Y-%m-%d")
            book.days[key] = _period("day", key)

        for i in range(MAX_WEEKS + 3):
            key = f"2026-0{(i % 9) + 1}-W{(i % 4) + 1}"
            # Ensure unique sorted keys
            key = f"2026-{(i // 4) + 1:02d}-W{(i % 4) + 1}"
            book.weeks[key] = _period("week", key)

        for i in range(MAX_MONTHS + 4):
            year = 2025 + (i // 12)
            month = (i % 12) + 1
            key = f"{year}-{month:02d}"
            book.months[key] = _period("month", key)

        store.save_book(book)
        reloaded = store.load_book("ETH-USD")
        assert len(reloaded.days) == MAX_DAYS
        assert len(reloaded.weeks) == MAX_WEEKS
        assert len(reloaded.months) == MAX_MONTHS


@pytest.mark.unit
class TestCorruptBookRecovery:
    def test_corrupt_json_starts_fresh(self, store_dir):
        path = store_dir / "BTC-USD.json"
        path.write_text("{not valid json", encoding="utf-8")

        store = SentimentStore(store_dir)
        book = store.load_book("BTC-USD")
        assert book.ticker == "BTC-USD"
        assert book.hours == {}
        assert book.days == {}

    def test_missing_keys_still_load(self, store_dir):
        path = store_dir / "BTC-USD.json"
        path.write_text(json.dumps({"ticker": "BTC-USD"}), encoding="utf-8")

        store = SentimentStore(store_dir)
        book = store.load_book("BTC-USD")
        assert book.hours == {}
        assert book.outcomes == []

    def test_atomic_save_produces_valid_json(self, store_dir):
        store = SentimentStore(store_dir)
        update_hierarchy(
            "BTC-USD",
            [_article()],
            store=store,
            when=datetime(2026, 7, 14, 9, tzinfo=timezone.utc),
        )
        raw = (store_dir / "BTC-USD.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        assert data["ticker"] == "BTC-USD"
        assert "hours" in data
        assert "days" in data
        assert "weeks" in data
        assert "months" in data
        # No leftover temp files
        assert list(store_dir.glob("*.tmp")) == []


@pytest.mark.unit
class TestHierarchyPromptWiring:
    def test_analyst_prompt_includes_hierarchy_markers(self, monkeypatch):
        from tradingagents.agents.analysts.sentiment_analyst import create_sentiment_analyst
        from tradingagents.agents.schemas import SentimentReport

        captured = {}

        monkeypatch.setattr(
            "tradingagents.agents.analysts.sentiment_analyst.run_sentiment_pipeline",
            lambda ticker, trade_date, llm: {
                "hierarchy_block": "## Hierarchical sentiment context\n- **2026-07-14T12Z**: Bullish 7.0/10",
                "horizon_block": "## Hierarchical sentiment context\n- **2026-07-14T12Z**: Bullish 7.0/10",
                "ranked_articles_block": "## Ranked\n- headline",
                "signals_block": "## Signals\nnone",
                "divergence_block": "## Divergence\nmixed",
                "stocktwits_block": "<st>",
                "reddit_block": "<reddit>",
            },
        )

        report = SentimentReport(
            overall_band=SentimentBand.BULLISH,
            overall_score=7.0,
            confidence="medium",
            narrative="Hierarchy looks constructive.",
        )
        structured = __import__("unittest.mock", fromlist=["MagicMock"]).MagicMock()
        structured.invoke.side_effect = lambda prompt: (
            captured.__setitem__("prompt", prompt) or report
        )
        llm = __import__("unittest.mock", fromlist=["MagicMock"]).MagicMock()
        llm.with_structured_output.return_value = structured

        create_sentiment_analyst(llm)(
            {
                "company_of_interest": "BTC-USD",
                "trade_date": "2026-07-14",
                "messages": [],
                "market_report": "",
            }
        )

        prompt_text = " ".join(str(m) for m in captured["prompt"])
        assert "<start_of_hierarchy>" in prompt_text
        assert "<end_of_hierarchy>" in prompt_text
        assert "Hierarchical sentiment context" in prompt_text
        assert "primary historical context" in prompt_text.lower() or "Hierarchical" in prompt_text
