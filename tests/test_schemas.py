import pytest
from pydantic import ValidationError

from podfact.agents.schemas import (
    ClaimExtractionResult,
    ExtractedClaim,
    ResearchResult,
    ResearchSource,
    SegmentationResult,
    SegmentBoundary,
    VerificationResult,
)


class TestResearchSource:
    def test_valid_relevance_score(self):
        src = ResearchSource(url="https://x.com", title="T", snippet="S", relevance_score=0.5)
        assert src.relevance_score == 0.5

    def test_relevance_score_bounds(self):
        ResearchSource(url="https://x.com", title="T", snippet="S", relevance_score=0.0)
        ResearchSource(url="https://x.com", title="T", snippet="S", relevance_score=1.0)

    def test_relevance_score_too_high(self):
        with pytest.raises(ValidationError):
            ResearchSource(url="https://x.com", title="T", snippet="S", relevance_score=1.5)

    def test_relevance_score_negative(self):
        with pytest.raises(ValidationError):
            ResearchSource(url="https://x.com", title="T", snippet="S", relevance_score=-0.1)


class TestVerificationResult:
    def test_valid_verdicts(self):
        for v in ("true", "false", "misleading", "unverified"):
            result = VerificationResult(verdict=v, confidence=0.8, explanation="ok")
            assert result.verdict == v

    def test_invalid_verdict(self):
        with pytest.raises(ValidationError):
            VerificationResult(verdict="maybe", confidence=0.8, explanation="ok")

    def test_confidence_bounds(self):
        VerificationResult(verdict="true", confidence=0.0, explanation="ok")
        VerificationResult(verdict="true", confidence=1.0, explanation="ok")

    def test_confidence_too_high(self):
        with pytest.raises(ValidationError):
            VerificationResult(verdict="true", confidence=1.1, explanation="ok")

    def test_needs_more_research_default(self):
        result = VerificationResult(verdict="true", confidence=0.9, explanation="ok")
        assert result.needs_more_research is False
        assert result.research_guidance is None

    def test_round_trip_serialization(self):
        original = VerificationResult(
            verdict="false", confidence=0.95, explanation="Disproven by evidence",
            needs_more_research=True, research_guidance="Search for X",
        )
        data = original.model_dump()
        restored = VerificationResult.model_validate(data)
        assert restored == original


class TestSegmentationResult:
    def test_round_trip(self):
        original = SegmentationResult(segments=[
            SegmentBoundary(start_sentence=0, end_sentence=5, topic="Intro"),
            SegmentBoundary(start_sentence=6, end_sentence=10, topic="Main"),
        ])
        data = original.model_dump()
        restored = SegmentationResult.model_validate(data)
        assert len(restored.segments) == 2
        assert restored.segments[0].topic == "Intro"


class TestClaimExtractionResult:
    def test_empty_claims(self):
        result = ClaimExtractionResult(claims=[])
        assert result.claims == []

    def test_with_claims(self):
        result = ClaimExtractionResult(claims=[
            ExtractedClaim(text="Earth is round", original_quote="the earth is round"),
        ])
        assert len(result.claims) == 1


class TestResearchResult:
    def test_empty(self):
        result = ResearchResult(sources=[], search_queries_used=["test query"])
        assert result.sources == []
        assert result.search_queries_used == ["test query"]
