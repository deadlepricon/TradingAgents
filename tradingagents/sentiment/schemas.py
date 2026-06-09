"""Pydantic models for the persistent sentiment pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

from tradingagents.agents.schemas import SentimentBand


class EventType(str, Enum):
    EARNINGS = "earnings"
    MACRO = "macro"
    REGULATORY = "regulatory"
    PRODUCT = "product"
    RUMOR = "rumor"
    OPINION = "opinion"
    OTHER = "other"


class StoredArticle(BaseModel):
    """A single ingested article or social post stored for ranking and rollups."""

    id: str
    ticker: str
    source: Literal["news", "stocktwits", "reddit"]
    title: str
    summary: str = ""
    url: str = ""
    publisher: str = ""
    published_at: Optional[datetime] = None
    ingested_at: datetime
    engagement: dict = Field(default_factory=dict)
    rule_score: float = 0.0
    importance_score: Optional[float] = None
    relevance_score: Optional[float] = None
    article_sentiment: Optional[float] = None
    score_rationale: Optional[str] = None
    event_type: Optional[EventType] = None


class ArticleScore(BaseModel):
    """LLM importance/relevance score for a single article."""

    article_id: str
    importance_score: float = Field(ge=1.0, le=10.0)
    relevance_score: float = Field(ge=1.0, le=10.0)
    event_type: EventType = EventType.OTHER
    one_line_rationale: str = ""


class ArticleScoreBatch(BaseModel):
    """Batch of LLM scores returned in one structured call."""

    scores: list[ArticleScore]


class HorizonSentiment(BaseModel):
    """Aggregated sentiment for a ticker over a time horizon."""

    ticker: str
    horizon: Literal["daily", "weekly", "monthly", "quarterly"]
    period_end_date: str
    overall_score: float
    overall_band: SentimentBand
    confidence: Literal["low", "medium", "high"]
    article_count: int
    source_diversity: int
    trend_vs_prior: Optional[float] = None
    top_article_ids: list[str] = Field(default_factory=list)
    computed_at: datetime


@dataclass
class ContrarianSignals:
    ticker: str
    trade_date: str
    stocktwits_bull_pct: Optional[int]
    stocktwits_bear_pct: Optional[int]
    stocktwits_sample_size: int
    retail_extreme_bullish: bool
    retail_extreme_bearish: bool
    reddit_attention_spike: bool
    reddit_top_score: Optional[int]


@dataclass
class DivergenceContext:
    ticker: str
    trade_date: str
    weekly_score: float
    return_5d_pct: Optional[float]
    price_vs_sma50: Literal["above", "below", "at", "unknown"]
    divergence_label: Literal[
        "aligned_bullish",
        "aligned_bearish",
        "bullish_sentiment_bearish_price",
        "bearish_sentiment_bullish_price",
        "mixed",
        "insufficient_data",
    ]


@dataclass
class SentimentContextRow:
    ticker: str
    trade_date: str
    weekly_score: Optional[float]
    daily_score: Optional[float]
    return_5d_pct: Optional[float]
    price_vs_sma50: Optional[str]
    divergence_label: Optional[str]
    retail_extreme_bullish: bool
    retail_extreme_bearish: bool
    computed_at: datetime


@dataclass
class SentimentOutcomeRow:
    ticker: str
    trade_date: str
    weekly_score: Optional[float]
    daily_score: Optional[float]
    divergence_label: Optional[str]
    retail_extreme_bullish: bool
    price_at_signal: Optional[float]
    forward_return_1d: Optional[float]
    forward_return_5d: Optional[float]
    recorded_at: datetime


@dataclass
class SourceCalibrationRow:
    source: str
    publisher: str
    asset_type: str
    reliability_weight: float
    sample_count: int
    avg_signed_return: Optional[float]
    updated_at: datetime
