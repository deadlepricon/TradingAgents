"""Outcome recording and source reliability calibration loop."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.stockstats_utils import load_ohlcv
from tradingagents.dataflows.symbol_utils import NoMarketDataError, normalize_symbol
from tradingagents.sentiment.schemas import SentimentOutcomeRow, SourceCalibrationRow
from tradingagents.sentiment.store import SentimentStore

logger = logging.getLogger(__name__)


def _close_on_or_before(ticker: str, date_str: str) -> float | None:
    try:
        data = load_ohlcv(normalize_symbol(ticker), date_str)
    except (NoMarketDataError, Exception):
        return None
    if data.empty:
        return None
    data = data.sort_values("Date")
    target = pd.to_datetime(date_str)
    eligible = data[data["Date"] <= target]
    if eligible.empty:
        return None
    return float(eligible.iloc[-1]["Close"])


def _forward_return_pct(
    ticker: str,
    trade_date: str,
    horizon_days: int,
    as_of_date: str,
) -> float | None:
    start_dt = datetime.strptime(trade_date, "%Y-%m-%d")
    end_dt = start_dt + timedelta(days=horizon_days)
    if end_dt.strftime("%Y-%m-%d") > as_of_date:
        return None

    start_price = _close_on_or_before(ticker, trade_date)
    end_price = _close_on_or_before(ticker, end_dt.strftime("%Y-%m-%d"))
    if start_price is None or end_price is None or start_price == 0:
        return None
    return round((end_price - start_price) / start_price * 100, 4)


def record_cycle_outcomes(cycle_result, store: SentimentStore | None = None) -> None:
    """Snapshot sentiment state + price for each ticker in the cycle."""
    store = store or SentimentStore()
    now = datetime.now(timezone.utc)

    for signal in cycle_result.signals:
        if signal.error:
            continue
        ticker = normalize_symbol(signal.ticker)
        trade_date = cycle_result.trade_date
        ctx = store.get_sentiment_context(ticker, trade_date)
        horizons = store.list_horizons(ticker, trade_date)
        daily_score = None
        weekly_score = None
        for h in horizons:
            if h.horizon == "daily":
                daily_score = h.overall_score
            elif h.horizon == "weekly":
                weekly_score = h.overall_score

        price = _close_on_or_before(ticker, trade_date)
        row = SentimentOutcomeRow(
            ticker=ticker,
            trade_date=trade_date,
            weekly_score=weekly_score or (ctx.weekly_score if ctx else None),
            daily_score=daily_score or (ctx.daily_score if ctx else None),
            divergence_label=ctx.divergence_label if ctx else None,
            retail_extreme_bullish=ctx.retail_extreme_bullish if ctx else False,
            price_at_signal=price,
            forward_return_1d=None,
            forward_return_5d=None,
            recorded_at=now,
        )
        store.upsert_sentiment_outcome(row)


def backfill_outcomes(store: SentimentStore, as_of_date: str) -> int:
    """Fill forward_return_1d/5d for matured rows. Returns count updated."""
    updated = 0
    for outcome in store.list_outcomes_needing_backfill(as_of_date):
        ret_1d = outcome.forward_return_1d
        ret_5d = outcome.forward_return_5d
        if ret_1d is None:
            ret_1d = _forward_return_pct(outcome.ticker, outcome.trade_date, 1, as_of_date)
        if ret_5d is None:
            ret_5d = _forward_return_pct(outcome.ticker, outcome.trade_date, 5, as_of_date)
        if ret_1d is None and ret_5d is None:
            continue
        store.update_outcome_forward_returns(
            outcome.ticker,
            outcome.trade_date,
            forward_return_1d=ret_1d,
            forward_return_5d=ret_5d,
        )
        updated += 1
    return updated


def update_source_calibration_weights(store: SentimentStore | None = None) -> int:
    """Adjust publisher reliability weights from matured outcomes."""
    store = store or SentimentStore()
    config = get_config()
    min_samples = config.get("sentiment_calibration_min_samples", 10)
    bounds = config.get("sentiment_calibration_weight_bounds", [0.5, 1.5])
    low, high = float(bounds[0]), float(bounds[1])
    shadow = config.get("sentiment_calibration_shadow_mode", True)
    updated = 0

    for outcome in store.list_matured_outcomes():
        if outcome.forward_return_5d is None or outcome.price_at_signal is None:
            continue
        articles = store.list_articles_for_ticker(
            outcome.ticker,
            since=outcome.trade_date,
            until=outcome.trade_date,
        )
        for article in articles:
            if article.article_sentiment is None:
                continue
            signed = 1.0 if article.article_sentiment > 6 else -1.0 if article.article_sentiment < 4 else 0.0
            if signed == 0.0:
                continue
            aligned = signed * outcome.forward_return_5d > 0
            current = store.get_reliability_weight(article.source, article.publisher or "unknown")
            existing_rows = {
                (r.source, r.publisher, r.asset_type): r
                for r in store.list_source_calibrations()
            }
            key = (article.source, article.publisher or "unknown", "stock")
            prev = existing_rows.get(key)
            sample_count = (prev.sample_count if prev else 0) + 1
            avg_signed = outcome.forward_return_5d * signed
            if prev and prev.avg_signed_return is not None:
                avg_signed = (prev.avg_signed_return * prev.sample_count + avg_signed) / sample_count

            delta = 0.05 if aligned else -0.05
            new_weight = max(low, min(high, current + delta))
            row = SourceCalibrationRow(
                source=article.source,
                publisher=article.publisher or "unknown",
                asset_type="stock",
                reliability_weight=new_weight,
                sample_count=sample_count,
                avg_signed_return=avg_signed,
                updated_at=datetime.now(timezone.utc),
            )
            if shadow:
                logger.info(
                    "Calibration shadow: %s/%s weight %.3f -> %.3f (samples=%d)",
                    article.source,
                    article.publisher,
                    current,
                    new_weight,
                    sample_count,
                )
                if sample_count >= min_samples:
                    store.upsert_source_calibration(row)
            elif sample_count >= min_samples:
                store.upsert_source_calibration(row)
            updated += 1
    return updated


def get_applied_reliability_weight(
    source: str,
    publisher: str,
    asset_type: str = "stock",
    store: SentimentStore | None = None,
) -> float:
    """Return reliability weight for ranking; respects shadow mode and min samples."""
    store = store or SentimentStore()
    config = get_config()
    if config.get("sentiment_calibration_shadow_mode", True):
        return 1.0
    min_samples = config.get("sentiment_calibration_min_samples", 10)
    rows = store.list_source_calibrations()
    for row in rows:
        if row.source == source and row.publisher == publisher and row.asset_type == asset_type:
            if row.sample_count >= min_samples:
                return row.reliability_weight
    return 1.0
