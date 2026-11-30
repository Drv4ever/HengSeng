"""Canonical Pydantic data contracts across ingestion, features, modeling, and reporting."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class SocialSourceConfig(BaseModel):
    id: str
    label: str
    apify_actor_id: str
    apify_fallback_actor_id: str | None = None
    apify_alt_actor_id: str | None = None
    base_url: str | None = None
    board_url_template: str | None = None
    talks_api_template: str | None = None
    channels: list[str] = Field(default_factory=list)


class AssetConfig(BaseModel):
    ticker: str
    local_code: str
    name: str
    local_name: str
    exchange: str
    currency: str
    timezone: str
    cashtags: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class ExchangeConfig(BaseModel):
    id: str
    name: str
    timezone: str
    currency: str
    market_hours_utc: str
    social_sources: list[SocialSourceConfig]
    assets: list[AssetConfig]


class SocialPost(BaseModel):
    post_id: str
    exchange: str
    ticker: str
    source: str
    actor_id: str
    timestamp_utc: datetime
    author: str = "anonymous"
    author_followers: int | None = None
    text: str
    likes: int = 0
    reposts: int = 0
    views: int = 0
    url: str | None = None
    language: str = "unknown"


class ScoredPost(SocialPost):
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    direction: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    implied_position: Literal["LONG", "SHORT", "NEUTRAL"] = "NEUTRAL"
    engagement_weight: float = 1.0
    mentioned_levels: list[float] = Field(default_factory=list)
    scoring_method: str = "lexicon"


class NewsArticle(BaseModel):
    article_id: str
    exchange: str
    ticker: str
    source: str = "exa"
    published_utc: datetime
    title: str
    url: str
    snippet: str
    sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    scoring_method: str = "lexicon"


class PriceBar(BaseModel):
    ticker: str
    exchange: str
    timestamp_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class SupportResistance(BaseModel):
    support_1: float
    support_2: float
    resistance_1: float
    resistance_2: float
    pivot: float
    crowd_targets: list[float] = Field(default_factory=list)
    method: str = "Hybrid(Swing+Pivot+Volume+Crowd)"


class OOSModelComparison(BaseModel):
    model_name: str
    rmse: float
    mae: float
    mape_pct: float
    directional_accuracy_pct: float
    strategy_sharpe: float
    cumulative_return_pct: float
    n_oos_samples: int


class TickerSignal(BaseModel):
    exchange: str
    ticker: str
    asset_name: str
    local_name: str
    currency: str
    current_price: float
    predicted_next_price: float
    predicted_return_pct: float
    prediction_low: float
    prediction_high: float
    horizon_label: str = "n+1"
    sentiment_score: float
    news_sentiment_score: float
    sentiment_divergence: float
    direction: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    position: Literal["LONG", "SHORT", "NEUTRAL"]
    position_size_pct: float
    mention_count: int
    source_breakdown: dict[str, int] = Field(default_factory=dict)
    total_engagement: int
    support_resistance: SupportResistance
    top_catalysts: list[str] = Field(default_factory=list)
    narrative_summary: str = ""
    actor_ids_used: list[str] = Field(default_factory=list)
