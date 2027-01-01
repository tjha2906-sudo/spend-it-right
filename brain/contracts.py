"""Shared data shapes. Every agent and the planner speak in these."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Topic(BaseModel):
    name: str = Field(description="Short topic name, e.g. 'sunscreen & spf'")
    keywords: list[str] = Field(
        description="4-10 lowercase words or short phrases that would appear in YouTube video "
                    "titles about this topic (English and common Hinglish/Hindi), e.g. 'spf', 'sunscreen'")


class GoalSpec(BaseModel):
    product: str = Field(description="What is being promoted, e.g. 'sunscreen'")
    audience: str = Field(description="Who the brand wants to reach, e.g. 'college students'")
    topics: list[Topic] = Field(description="3-5 content topics this audience watches that fit the product")
    creator_type: Literal["micro", "mid", "macro", "any"] = Field(
        description="micro (<100k subscribers), mid (100k-1M), macro (>1M) or any")
    avoid: list[str] = Field(description="Lowercase title words for content the brand should avoid")
    budget_inr: Optional[int] = Field(default=None, description="Leave null. Filled by code.")
    is_valid_campaign: bool = Field(
        default=True,
        description="False if the message is just a greeting, chitchat, random gibberish, or not a campaign request.",
    )
    is_beauty_domain: bool = Field(
        default=True,
        description="True for beauty, skincare, makeup, haircare, fragrance, grooming, or personal-care campaigns "
                    "(or unspecified general beauty with tier). False for unrelated domains like electronics, "
                    "vehicles, crypto, food, real estate, or pets.",
    )


class PushIntent(BaseModel):
    intent: Literal["why_not", "why", "change_budget", "exclude", "include",
                    "change_goal", "approve", "question"]
    creator_id: Optional[str] = Field(default=None, description="Creator code like 'C017' if mentioned")


class TrendOut(BaseModel):
    topic: str
    growth: Optional[float]      # e.g. 0.34 = topic doing 34% better than beauty overall, recent vs before
    label: Literal["rising", "flat", "falling", "unknown"]
    recent_posts: int
    dec_posts: int = 0
    dec_volume_growth: Optional[float] = None
    source: str = "trend_scout_standin"


class IntelOut(BaseModel):
    creator_id: str
    views_p10: float
    views_p50: float
    views_p90: float
    topic_lift: float = 1.0
    topic_posts: int = 0
    recent_posts: int = 0
    source: str = "influencer_intel_standin"


class AuditOut(BaseModel):
    creator_id: str
    anomaly: bool
    reasons: list[str] = []
    content_tags: list[str] = []
    brand_fit: float = 0.0
    avoid_hits: int = 0
    source: str = "campaign_auditor_standin"