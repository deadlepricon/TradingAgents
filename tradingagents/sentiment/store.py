"""Per-ticker hierarchical sentiment store (hour → day → week → month).

Each ticker gets one JSON file under ``logs/sentiment/<TICKER>.json``.
Raw articles are not persisted — only compact period summaries.
"""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from tradingagents.agents.schemas import SentimentBand
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.utils import safe_ticker_component
from tradingagents.sentiment.schemas import (
    HorizonSentiment,
    PeriodSummary,
    SentimentContextRow,
    SentimentOutcomeRow,
    SourceCalibrationRow,
    TickerSentimentBook,
)

logger = logging.getLogger(__name__)

# Retention caps — keep the hierarchy small enough for the LLM context window.
MAX_HOURS = 48
MAX_DAYS = 14
MAX_WEEKS = 8
MAX_MONTHS = 12
MAX_OUTCOMES = 60


def get_sentiment_dir() -> Path:
    config = get_config()
    raw = config.get("sentiment_store_dir", "logs/sentiment")
    path = Path(raw)
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[2]
        path = project_root / path
    return path


def get_db_path() -> Path:
    """Deprecated alias — returns the sentiment directory for compatibility."""
    return get_sentiment_dir()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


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


def _serialize(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, SentimentBand):
        return obj.value
    if hasattr(obj, "model_dump"):
        data = obj.model_dump()
        return {k: _serialize(v) for k, v in data.items()}
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize(v) for v in obj]
    return obj


def _period_from_dict(data: dict) -> PeriodSummary:
    band = data.get("band", "Neutral")
    if isinstance(band, str):
        try:
            band = SentimentBand(band)
        except ValueError:
            band = SentimentBand.NEUTRAL
    return PeriodSummary(
        level=data.get("level", "day"),
        key=data["key"],
        score=float(data.get("score", 5.0)),
        band=band,
        confidence=data.get("confidence", "low"),
        summary=data.get("summary", ""),
        themes=list(data.get("themes") or []),
        headlines=list(data.get("headlines") or []),
        source_mix=dict(data.get("source_mix") or {}),
        item_count=int(data.get("item_count", 0)),
        trend_vs_prior=data.get("trend_vs_prior"),
        updated_at=_str_to_dt(data.get("updated_at")) or _utc_now(),
    )


def _context_from_dict(data: Optional[dict]) -> Optional[SentimentContextRow]:
    if not data:
        return None
    return SentimentContextRow(
        ticker=data["ticker"],
        trade_date=data["trade_date"],
        weekly_score=data.get("weekly_score"),
        daily_score=data.get("daily_score"),
        return_5d_pct=data.get("return_5d_pct"),
        price_vs_sma50=data.get("price_vs_sma50"),
        divergence_label=data.get("divergence_label"),
        retail_extreme_bullish=bool(data.get("retail_extreme_bullish")),
        retail_extreme_bearish=bool(data.get("retail_extreme_bearish")),
        computed_at=_str_to_dt(data.get("computed_at")) or _utc_now(),
    )


def _outcome_from_dict(data: dict) -> SentimentOutcomeRow:
    return SentimentOutcomeRow(
        ticker=data["ticker"],
        trade_date=data["trade_date"],
        weekly_score=data.get("weekly_score"),
        daily_score=data.get("daily_score"),
        divergence_label=data.get("divergence_label"),
        retail_extreme_bullish=bool(data.get("retail_extreme_bullish")),
        price_at_signal=data.get("price_at_signal"),
        forward_return_1d=data.get("forward_return_1d"),
        forward_return_5d=data.get("forward_return_5d"),
        recorded_at=_str_to_dt(data.get("recorded_at")) or _utc_now(),
    )


def _book_from_dict(data: dict) -> TickerSentimentBook:
    return TickerSentimentBook(
        ticker=data["ticker"],
        hours={k: _period_from_dict(v) for k, v in (data.get("hours") or {}).items()},
        days={k: _period_from_dict(v) for k, v in (data.get("days") or {}).items()},
        weeks={k: _period_from_dict(v) for k, v in (data.get("weeks") or {}).items()},
        months={k: _period_from_dict(v) for k, v in (data.get("months") or {}).items()},
        last_context=_context_from_dict(data.get("last_context")),
        outcomes=[_outcome_from_dict(o) for o in (data.get("outcomes") or [])],
    )


def _trim_dict(items: dict[str, PeriodSummary], max_items: int) -> dict[str, PeriodSummary]:
    if len(items) <= max_items:
        return items
    keep = sorted(items.keys())[-max_items:]
    return {k: items[k] for k in keep}


def _period_key_on_or_before(key: str, trade_date: str, level: str) -> bool:
    """Return True when a hierarchy key is on or before *trade_date*."""
    try:
        if level == "day":
            return key <= trade_date
        if level == "month":
            return key <= trade_date[:7]
        if level == "week" and "-W" in key:
            month, week_s = key.rsplit("-W", 1)
            week_num = int(week_s)
            # Week Wn covers days ((n-1)*7+1)..min(n*7, month_end).
            # Eligible once the week has started (start day ≤ trade_date).
            start_day = (week_num - 1) * 7 + 1
            return f"{month}-{start_day:02d}" <= trade_date
    except (ValueError, TypeError):
        return False
    return key <= trade_date


class SentimentStore:
    """JSON hierarchy store — one file per ticker."""

    def __init__(self, root: Optional[Path] = None, db_path: Optional[Path] = None):
        # ``db_path`` accepted for backward-compat with older callers/tests.
        if root is not None:
            self.root = Path(root)
        elif db_path is not None:
            path = Path(db_path)
            self.root = path if path.is_dir() or path.suffix == "" else path.parent
        else:
            self.root = get_sentiment_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self._calibration_path = self.root / "_source_calibration.json"

    def _ticker_path(self, ticker: str) -> Path:
        return self.root / f"{safe_ticker_component(ticker)}.json"

    def load_book(self, ticker: str) -> TickerSentimentBook:
        path = self._ticker_path(ticker)
        if not path.exists():
            return TickerSentimentBook(ticker=ticker)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            book = _book_from_dict(data)
            book.ticker = ticker
            return book
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            # Quarantine corrupt books so the next save cannot silently wipe history.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            quarantine = path.with_name(f"{path.name}.corrupt.{stamp}")
            try:
                path.replace(quarantine)
                logger.warning(
                    "Corrupt sentiment book for %s (%s) — quarantined to %s",
                    ticker, exc, quarantine,
                )
            except OSError:
                logger.warning(
                    "Corrupt sentiment book for %s (%s) — starting fresh",
                    ticker, exc,
                )
            return TickerSentimentBook(ticker=ticker)

    def save_book(self, book: TickerSentimentBook) -> None:
        book.hours = _trim_dict(book.hours, MAX_HOURS)
        book.days = _trim_dict(book.days, MAX_DAYS)
        book.weeks = _trim_dict(book.weeks, MAX_WEEKS)
        book.months = _trim_dict(book.months, MAX_MONTHS)
        if len(book.outcomes) > MAX_OUTCOMES:
            book.outcomes = sorted(book.outcomes, key=lambda o: o.trade_date)[-MAX_OUTCOMES:]

        path = self._ticker_path(book.ticker)
        payload = {
            "ticker": book.ticker,
            "hours": {k: _serialize(v) for k, v in book.hours.items()},
            "days": {k: _serialize(v) for k, v in book.days.items()},
            "weeks": {k: _serialize(v) for k, v in book.weeks.items()},
            "months": {k: _serialize(v) for k, v in book.months.items()},
            "last_context": _serialize(book.last_context),
            "outcomes": [_serialize(o) for o in book.outcomes],
            "updated_at": _utc_now().isoformat(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace so a crash mid-write cannot corrupt the book.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            delete=False,
            suffix=".tmp",
        ) as tmp:
            json.dump(payload, tmp, indent=2)
            tmp_path = Path(tmp.name)
        tmp_path.replace(path)

    def upsert_period(self, ticker: str, summary: PeriodSummary) -> TickerSentimentBook:
        book = self.load_book(ticker)
        bucket = {
            "hour": book.hours,
            "day": book.days,
            "week": book.weeks,
            "month": book.months,
        }[summary.level]
        bucket[summary.key] = summary
        self.save_book(book)
        return book

    # ------------------------------------------------------------------
    # Context / outcomes / calibration (no article corpus)
    # ------------------------------------------------------------------

    def upsert_sentiment_context(self, row: SentimentContextRow) -> None:
        book = self.load_book(row.ticker)
        book.last_context = row
        self.save_book(book)

    def get_sentiment_context(self, ticker: str, trade_date: str) -> Optional[SentimentContextRow]:
        book = self.load_book(ticker)
        if book.last_context and book.last_context.trade_date == trade_date:
            return book.last_context
        return None

    def upsert_sentiment_outcome(self, row: SentimentOutcomeRow) -> None:
        book = self.load_book(row.ticker)
        book.outcomes = [o for o in book.outcomes if o.trade_date != row.trade_date]
        book.outcomes.append(row)
        self.save_book(book)

    def list_outcomes_needing_backfill(self, as_of_date: str) -> list[SentimentOutcomeRow]:
        results: list[SentimentOutcomeRow] = []
        for path in self.root.glob("*.json"):
            if path.name.startswith("_"):
                continue
            try:
                book = _book_from_dict(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
            for outcome in book.outcomes:
                if outcome.trade_date >= as_of_date:
                    continue
                if outcome.forward_return_1d is None or outcome.forward_return_5d is None:
                    results.append(outcome)
        return results

    def list_matured_outcomes(self) -> list[SentimentOutcomeRow]:
        results: list[SentimentOutcomeRow] = []
        for path in self.root.glob("*.json"):
            if path.name.startswith("_"):
                continue
            try:
                book = _book_from_dict(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
            for outcome in book.outcomes:
                if outcome.forward_return_5d is not None:
                    results.append(outcome)
        return results

    def update_outcome_forward_returns(
        self,
        ticker: str,
        trade_date: str,
        *,
        forward_return_1d: Optional[float],
        forward_return_5d: Optional[float],
    ) -> None:
        book = self.load_book(ticker)
        for outcome in book.outcomes:
            if outcome.trade_date != trade_date:
                continue
            if forward_return_1d is not None:
                outcome.forward_return_1d = forward_return_1d
            if forward_return_5d is not None:
                outcome.forward_return_5d = forward_return_5d
        self.save_book(book)

    def list_horizons(self, ticker: str, trade_date: str) -> list[HorizonSentiment]:
        """Project day/week/month summaries into HorizonSentiment for callers."""
        book = self.load_book(ticker)
        out: list[HorizonSentiment] = []
        mapping = [
            ("day", "daily", book.days),
            ("week", "weekly", book.weeks),
            ("month", "monthly", book.months),
        ]
        for level, horizon, bucket in mapping:
            keys = sorted(
                k for k in bucket
                if _period_key_on_or_before(k, trade_date, level)
            )
            if not keys:
                continue
            summary = bucket[keys[-1]]
            out.append(
                HorizonSentiment(
                    ticker=ticker,
                    horizon=horizon,  # type: ignore[arg-type]
                    period_end_date=trade_date,
                    overall_score=summary.score,
                    overall_band=summary.band,
                    confidence=summary.confidence,
                    article_count=summary.item_count,
                    source_diversity=len(summary.source_mix),
                    trend_vs_prior=summary.trend_vs_prior,
                    computed_at=summary.updated_at,
                    summary=summary.summary,
                )
            )
        return out

    # Source calibration still lives in a tiny shared JSON (publisher weights).
    def upsert_source_calibration(self, row: SourceCalibrationRow) -> None:
        rows = self.list_source_calibrations()
        rows = [
            r for r in rows
            if not (
                r.source == row.source
                and r.publisher == row.publisher
                and r.asset_type == row.asset_type
            )
        ]
        rows.append(row)
        payload = [_serialize(r) for r in rows]
        self._calibration_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_source_calibrations(self) -> list[SourceCalibrationRow]:
        if not self._calibration_path.exists():
            return []
        try:
            raw = json.loads(self._calibration_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        results = []
        for item in raw:
            results.append(
                SourceCalibrationRow(
                    source=item["source"],
                    publisher=item["publisher"],
                    asset_type=item.get("asset_type", "stock"),
                    reliability_weight=float(item.get("reliability_weight", 1.0)),
                    sample_count=int(item.get("sample_count", 0)),
                    avg_signed_return=item.get("avg_signed_return"),
                    updated_at=_str_to_dt(item.get("updated_at")) or _utc_now(),
                )
            )
        return results

    def get_reliability_weight(self, source: str, publisher: str, asset_type: str = "stock") -> float:
        for row in self.list_source_calibrations():
            if row.source == source and row.publisher == publisher and row.asset_type == asset_type:
                return row.reliability_weight
        return 1.0

    # ------------------------------------------------------------------
    # Deprecated article APIs — no-ops / empty so old call sites don't crash
    # ------------------------------------------------------------------

    def upsert_article(self, article: Any) -> None:
        logger.debug("upsert_article ignored — articles are no longer persisted")

    def get_article(self, article_id: str) -> None:
        return None

    def update_article_metadata(self, article_id: str, **kwargs: Any) -> None:
        return None

    def list_articles_for_ticker(self, *args: Any, **kwargs: Any) -> list:
        return []

    def get_top_ranked_articles(self, *args: Any, **kwargs: Any) -> list:
        return []

    def prune_old_articles(self, retention_days: int = 365) -> int:
        return 0

    def upsert_horizon(self, hs: HorizonSentiment) -> None:
        # Horizons are written via PeriodSummary upserts in rollups.
        return None
