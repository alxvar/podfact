from typing import Literal

from pydantic import BaseModel, Field


# --- Segmentation ---


class SegmentBoundary(BaseModel):
    start_sentence: int
    end_sentence: int  # inclusive
    topic: str


class SegmentationResult(BaseModel):
    segments: list[SegmentBoundary]


# --- Claim Extraction ---


class ExtractedClaim(BaseModel):
    text: str  # normalized, clear factual statement
    original_quote: str  # verbatim from transcript


class ClaimExtractionResult(BaseModel):
    claims: list[ExtractedClaim]


# --- Research ---


class ResearchSource(BaseModel):
    url: str
    title: str
    snippet: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class ResearchResult(BaseModel):
    sources: list[ResearchSource]
    search_queries_used: list[str]


# --- Verification ---


class VerificationResult(BaseModel):
    verdict: Literal["true", "false", "misleading", "unverified"]
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str
    needs_more_research: bool = False
    research_guidance: str | None = None
