"""Pydantic models for the persistent sentiment pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from tradingagents.agents.schemas import SentimentBand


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


class ArticleScore(BaseModel):
    """LLM importance/relevance score for a single article."""

    article_id: str
    importance_score: float = Field(ge=1.0, le=10.0)
    relevance_score: float = Field(ge=1.0, le=10.0)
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
