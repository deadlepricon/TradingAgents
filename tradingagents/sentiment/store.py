"""SQLite persistence for ranked articles and horizon sentiment rollups."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from tradingagents.dataflows.config import get_config
from tradingagents.sentiment.schemas import (
    EventType,
    HorizonSentiment,
    SentimentContextRow,
    SentimentOutcomeRow,
    SourceCalibrationRow,
    StoredArticle,
)


def _default_db_path() -> Path:
    config = get_config()
    raw = config.get("sentiment_db_path", "logs/sentiment.db")
    path = Path(raw)
    if not path.is_absolute():
        # Resolve relative to project root (parent of tradingagents package).
        project_root = Path(__file__).resolve().parents[2]
        path = project_root / path
    return path


def get_db_path() -> Path:
    return _default_db_path()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT,
    url TEXT,
    publisher TEXT,
    published_at TEXT,
    ingested_at TEXT NOT NULL,
    engagement_json TEXT,
    rule_score REAL,
    importance_score REAL,
    relevance_score REAL,
    article_sentiment REAL,
    score_rationale TEXT,
    event_type TEXT
);

CREATE INDEX IF NOT EXISTS idx_articles_ticker_published
    ON articles(ticker, published_at);
CREATE INDEX IF NOT EXISTS idx_articles_ticker_ingested
    ON articles(ticker, ingested_at);

CREATE TABLE IF NOT EXISTS horizon_sentiment (
    ticker TEXT NOT NULL,
    horizon TEXT NOT NULL,
    period_end_date TEXT NOT NULL,
    overall_score REAL,
    overall_band TEXT,
    confidence TEXT,
    article_count INTEGER,
    source_diversity INTEGER,
    trend_vs_prior REAL,
    top_article_ids TEXT,
    computed_at TEXT NOT NULL,
    PRIMARY KEY (ticker, horizon, period_end_date)
);

CREATE TABLE IF NOT EXISTS sentiment_context (
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    weekly_score REAL,
    daily_score REAL,
    return_5d_pct REAL,
    price_vs_sma50 TEXT,
    divergence_label TEXT,
    retail_extreme_bullish INTEGER,
    retail_extreme_bearish INTEGER,
    computed_at TEXT NOT NULL,
    PRIMARY KEY (ticker, trade_date)
);

CREATE TABLE IF NOT EXISTS sentiment_outcomes (
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    weekly_score REAL,
    daily_score REAL,
    divergence_label TEXT,
    retail_extreme_bullish INTEGER,
    price_at_signal REAL,
    forward_return_1d REAL,
    forward_return_5d REAL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (ticker, trade_date)
);

CREATE TABLE IF NOT EXISTS source_calibration (
    source TEXT NOT NULL,
    publisher TEXT NOT NULL,
    asset_type TEXT NOT NULL DEFAULT 'stock',
    reliability_weight REAL NOT NULL DEFAULT 1.0,
    sample_count INTEGER NOT NULL DEFAULT 0,
    avg_signed_return REAL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (source, publisher, asset_type)
);
"""


@contextmanager
def _connect(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        try:
            conn.execute("ALTER TABLE articles ADD COLUMN event_type TEXT")
        except sqlite3.OperationalError:
            pass
        yield conn
        conn.commit()
    finally:
        conn.close()


def _dt_to_str(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _str_to_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    return datetime.fromisoformat(value)


def _row_to_article(row: sqlite3.Row) -> StoredArticle:
    engagement = json.loads(row["engagement_json"] or "{}")
    event_raw = row["event_type"] if "event_type" in row.keys() else None
    event_type = EventType(event_raw) if event_raw else None
    return StoredArticle(
        id=row["id"],
        ticker=row["ticker"],
        source=row["source"],
        title=row["title"],
        summary=row["summary"] or "",
        url=row["url"] or "",
        publisher=row["publisher"] or "",
        published_at=_str_to_dt(row["published_at"]),
        ingested_at=datetime.fromisoformat(row["ingested_at"]),
        engagement=engagement,
        rule_score=row["rule_score"] or 0.0,
        importance_score=row["importance_score"],
        relevance_score=row["relevance_score"],
        article_sentiment=row["article_sentiment"],
        score_rationale=row["score_rationale"],
        event_type=event_type,
    )


class SentimentStore:
    """CRUD wrapper around the sentiment SQLite database."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or get_db_path()

    def upsert_article(self, article: StoredArticle) -> None:
        with _connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO articles (
                    id, ticker, source, title, summary, url, publisher,
                    published_at, ingested_at, engagement_json, rule_score,
                    importance_score, relevance_score, article_sentiment,
                    score_rationale, event_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    ticker=excluded.ticker,
                    source=excluded.source,
                    title=excluded.title,
                    summary=excluded.summary,
                    url=excluded.url,
                    publisher=excluded.publisher,
                    published_at=excluded.published_at,
                    ingested_at=excluded.ingested_at,
                    engagement_json=excluded.engagement_json,
                    rule_score=excluded.rule_score,
                    importance_score=COALESCE(excluded.importance_score, articles.importance_score),
                    relevance_score=COALESCE(excluded.relevance_score, articles.relevance_score),
                    article_sentiment=COALESCE(excluded.article_sentiment, articles.article_sentiment),
                    score_rationale=COALESCE(excluded.score_rationale, articles.score_rationale),
                    event_type=COALESCE(excluded.event_type, articles.event_type)
                """,
                (
                    article.id,
                    article.ticker,
                    article.source,
                    article.title,
                    article.summary,
                    article.url,
                    article.publisher,
                    _dt_to_str(article.published_at),
                    _dt_to_str(article.ingested_at),
                    json.dumps(article.engagement),
                    article.rule_score,
                    article.importance_score,
                    article.relevance_score,
                    article.article_sentiment,
                    article.score_rationale,
                    article.event_type.value if article.event_type else None,
                ),
            )

    def update_article_metadata(
        self,
        article_id: str,
        *,
        importance_score: Optional[float] = None,
        relevance_score: Optional[float] = None,
        score_rationale: str = "",
        event_type: Optional[EventType] = None,
    ) -> None:
        with _connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE articles
                SET importance_score = COALESCE(?, importance_score),
                    relevance_score = COALESCE(?, relevance_score),
                    score_rationale = COALESCE(?, score_rationale),
                    event_type = COALESCE(?, event_type)
                WHERE id = ?
                """,
                (
                    importance_score,
                    relevance_score,
                    score_rationale or None,
                    event_type.value if event_type else None,
                    article_id,
                ),
            )

    def update_article_scores(
        self,
        article_id: str,
        *,
        importance_score: float,
        relevance_score: float,
        score_rationale: str = "",
        event_type: Optional[EventType] = None,
    ) -> None:
        self.update_article_metadata(
            article_id,
            importance_score=importance_score,
            relevance_score=relevance_score,
            score_rationale=score_rationale,
            event_type=event_type,
        )

    def get_article(self, article_id: str) -> Optional[StoredArticle]:
        with _connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM articles WHERE id = ?", (article_id,)
            ).fetchone()
        return _row_to_article(row) if row else None

    def list_articles_for_ticker(
        self,
        ticker: str,
        *,
        since: Optional[str] = None,
        until: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[StoredArticle]:
        clauses = ["ticker = ?"]
        params: list = [ticker]
        if since:
            clauses.append("COALESCE(published_at, ingested_at) >= ?")
            params.append(since)
        if until:
            clauses.append("COALESCE(published_at, ingested_at) <= ?")
            params.append(until + "T23:59:59")
        sql = f"SELECT * FROM articles WHERE {' AND '.join(clauses)} ORDER BY rule_score DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with _connect(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_article(r) for r in rows]

    def get_top_ranked_articles(
        self,
        ticker: str,
        *,
        days: int = 7,
        limit: int = 15,
        reference_date: Optional[str] = None,
    ) -> list[StoredArticle]:
        """Return top articles by combined rule + importance score within a window."""
        from datetime import datetime, timedelta

        ref = reference_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        start = (datetime.strptime(ref, "%Y-%m-%d") - timedelta(days=days)).strftime("%Y-%m-%d")
        articles = self.list_articles_for_ticker(ticker, since=start, until=ref)
        articles.sort(
            key=lambda a: (
                (a.importance_score or 0) * 0.6 + a.rule_score * 10 * 0.4,
                a.published_at or a.ingested_at,
            ),
            reverse=True,
        )
        return articles[:limit]

    def upsert_horizon(self, horizon: HorizonSentiment) -> None:
        with _connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO horizon_sentiment (
                    ticker, horizon, period_end_date, overall_score, overall_band,
                    confidence, article_count, source_diversity, trend_vs_prior,
                    top_article_ids, computed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, horizon, period_end_date) DO UPDATE SET
                    overall_score=excluded.overall_score,
                    overall_band=excluded.overall_band,
                    confidence=excluded.confidence,
                    article_count=excluded.article_count,
                    source_diversity=excluded.source_diversity,
                    trend_vs_prior=excluded.trend_vs_prior,
                    top_article_ids=excluded.top_article_ids,
                    computed_at=excluded.computed_at
                """,
                (
                    horizon.ticker,
                    horizon.horizon,
                    horizon.period_end_date,
                    horizon.overall_score,
                    horizon.overall_band.value,
                    horizon.confidence,
                    horizon.article_count,
                    horizon.source_diversity,
                    horizon.trend_vs_prior,
                    json.dumps(horizon.top_article_ids),
                    _dt_to_str(horizon.computed_at),
                ),
            )

    def get_horizon(
        self,
        ticker: str,
        horizon: str,
        period_end_date: str,
    ) -> Optional[HorizonSentiment]:
        with _connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT * FROM horizon_sentiment
                WHERE ticker = ? AND horizon = ? AND period_end_date = ?
                """,
                (ticker, horizon, period_end_date),
            ).fetchone()
        if not row:
            return None
        from tradingagents.agents.schemas import SentimentBand

        return HorizonSentiment(
            ticker=row["ticker"],
            horizon=row["horizon"],
            period_end_date=row["period_end_date"],
            overall_score=row["overall_score"],
            overall_band=SentimentBand(row["overall_band"]),
            confidence=row["confidence"],
            article_count=row["article_count"],
            source_diversity=row["source_diversity"],
            trend_vs_prior=row["trend_vs_prior"],
            top_article_ids=json.loads(row["top_article_ids"] or "[]"),
            computed_at=datetime.fromisoformat(row["computed_at"]),
        )

    def list_horizons(
        self,
        ticker: str,
        period_end_date: str,
        horizons: Optional[list[str]] = None,
    ) -> list[HorizonSentiment]:
        wanted = horizons or ["daily", "weekly", "monthly", "quarterly"]
        results = []
        for h in wanted:
            row = self.get_horizon(ticker, h, period_end_date)
            if row:
                results.append(row)
        return results

    def prune_old_articles(self, retention_days: int) -> int:
        from datetime import datetime, timedelta

        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
        with _connect(self.db_path) as conn:
            cur = conn.execute(
                "DELETE FROM articles WHERE ingested_at < ?", (cutoff,)
            )
            return cur.rowcount

    def upsert_sentiment_context(self, row: SentimentContextRow) -> None:
        with _connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sentiment_context (
                    ticker, trade_date, weekly_score, daily_score, return_5d_pct,
                    price_vs_sma50, divergence_label, retail_extreme_bullish,
                    retail_extreme_bearish, computed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, trade_date) DO UPDATE SET
                    weekly_score=excluded.weekly_score,
                    daily_score=excluded.daily_score,
                    return_5d_pct=excluded.return_5d_pct,
                    price_vs_sma50=excluded.price_vs_sma50,
                    divergence_label=excluded.divergence_label,
                    retail_extreme_bullish=excluded.retail_extreme_bullish,
                    retail_extreme_bearish=excluded.retail_extreme_bearish,
                    computed_at=excluded.computed_at
                """,
                (
                    row.ticker,
                    row.trade_date,
                    row.weekly_score,
                    row.daily_score,
                    row.return_5d_pct,
                    row.price_vs_sma50,
                    row.divergence_label,
                    int(row.retail_extreme_bullish),
                    int(row.retail_extreme_bearish),
                    _dt_to_str(row.computed_at),
                ),
            )

    def get_sentiment_context(
        self,
        ticker: str,
        trade_date: str,
    ) -> Optional[SentimentContextRow]:
        with _connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM sentiment_context WHERE ticker = ? AND trade_date = ?",
                (ticker, trade_date),
            ).fetchone()
        if not row:
            return None
        return SentimentContextRow(
            ticker=row["ticker"],
            trade_date=row["trade_date"],
            weekly_score=row["weekly_score"],
            daily_score=row["daily_score"],
            return_5d_pct=row["return_5d_pct"],
            price_vs_sma50=row["price_vs_sma50"],
            divergence_label=row["divergence_label"],
            retail_extreme_bullish=bool(row["retail_extreme_bullish"]),
            retail_extreme_bearish=bool(row["retail_extreme_bearish"]),
            computed_at=datetime.fromisoformat(row["computed_at"]),
        )

    def upsert_sentiment_outcome(self, row: SentimentOutcomeRow) -> None:
        with _connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sentiment_outcomes (
                    ticker, trade_date, weekly_score, daily_score, divergence_label,
                    retail_extreme_bullish, price_at_signal, forward_return_1d,
                    forward_return_5d, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, trade_date) DO UPDATE SET
                    weekly_score=excluded.weekly_score,
                    daily_score=excluded.daily_score,
                    divergence_label=excluded.divergence_label,
                    retail_extreme_bullish=excluded.retail_extreme_bullish,
                    price_at_signal=COALESCE(excluded.price_at_signal, sentiment_outcomes.price_at_signal),
                    forward_return_1d=COALESCE(excluded.forward_return_1d, sentiment_outcomes.forward_return_1d),
                    forward_return_5d=COALESCE(excluded.forward_return_5d, sentiment_outcomes.forward_return_5d),
                    recorded_at=excluded.recorded_at
                """,
                (
                    row.ticker,
                    row.trade_date,
                    row.weekly_score,
                    row.daily_score,
                    row.divergence_label,
                    int(row.retail_extreme_bullish),
                    row.price_at_signal,
                    row.forward_return_1d,
                    row.forward_return_5d,
                    _dt_to_str(row.recorded_at),
                ),
            )

    def list_outcomes_needing_backfill(self, as_of_date: str) -> list[SentimentOutcomeRow]:
        with _connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM sentiment_outcomes
                WHERE (forward_return_1d IS NULL OR forward_return_5d IS NULL)
                  AND trade_date <= ?
                ORDER BY trade_date
                """,
                (as_of_date,),
            ).fetchall()
        return [
            SentimentOutcomeRow(
                ticker=r["ticker"],
                trade_date=r["trade_date"],
                weekly_score=r["weekly_score"],
                daily_score=r["daily_score"],
                divergence_label=r["divergence_label"],
                retail_extreme_bullish=bool(r["retail_extreme_bullish"]),
                price_at_signal=r["price_at_signal"],
                forward_return_1d=r["forward_return_1d"],
                forward_return_5d=r["forward_return_5d"],
                recorded_at=datetime.fromisoformat(r["recorded_at"]),
            )
            for r in rows
        ]

    def update_outcome_forward_returns(
        self,
        ticker: str,
        trade_date: str,
        *,
        forward_return_1d: Optional[float] = None,
        forward_return_5d: Optional[float] = None,
    ) -> None:
        with _connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE sentiment_outcomes
                SET forward_return_1d = COALESCE(?, forward_return_1d),
                    forward_return_5d = COALESCE(?, forward_return_5d)
                WHERE ticker = ? AND trade_date = ?
                """,
                (forward_return_1d, forward_return_5d, ticker, trade_date),
            )

    def list_matured_outcomes(self) -> list[SentimentOutcomeRow]:
        with _connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM sentiment_outcomes
                WHERE forward_return_5d IS NOT NULL
                ORDER BY trade_date DESC
                """
            ).fetchall()
        return [
            SentimentOutcomeRow(
                ticker=r["ticker"],
                trade_date=r["trade_date"],
                weekly_score=r["weekly_score"],
                daily_score=r["daily_score"],
                divergence_label=r["divergence_label"],
                retail_extreme_bullish=bool(r["retail_extreme_bullish"]),
                price_at_signal=r["price_at_signal"],
                forward_return_1d=r["forward_return_1d"],
                forward_return_5d=r["forward_return_5d"],
                recorded_at=datetime.fromisoformat(r["recorded_at"]),
            )
            for r in rows
        ]

    def get_reliability_weight(
        self,
        source: str,
        publisher: str,
        asset_type: str = "stock",
    ) -> float:
        with _connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT reliability_weight FROM source_calibration
                WHERE source = ? AND publisher = ? AND asset_type = ?
                """,
                (source, publisher, asset_type),
            ).fetchone()
        return float(row["reliability_weight"]) if row else 1.0

    def upsert_source_calibration(self, row: SourceCalibrationRow) -> None:
        with _connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO source_calibration (
                    source, publisher, asset_type, reliability_weight,
                    sample_count, avg_signed_return, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, publisher, asset_type) DO UPDATE SET
                    reliability_weight=excluded.reliability_weight,
                    sample_count=excluded.sample_count,
                    avg_signed_return=excluded.avg_signed_return,
                    updated_at=excluded.updated_at
                """,
                (
                    row.source,
                    row.publisher,
                    row.asset_type,
                    row.reliability_weight,
                    row.sample_count,
                    row.avg_signed_return,
                    _dt_to_str(row.updated_at),
                ),
            )

    def list_source_calibrations(self) -> list[SourceCalibrationRow]:
        with _connect(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM source_calibration").fetchall()
        return [
            SourceCalibrationRow(
                source=r["source"],
                publisher=r["publisher"],
                asset_type=r["asset_type"],
                reliability_weight=r["reliability_weight"],
                sample_count=r["sample_count"],
                avg_signed_return=r["avg_signed_return"],
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]
