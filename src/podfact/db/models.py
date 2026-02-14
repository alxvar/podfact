import enum
from datetime import datetime
from typing import Optional
from uuid import uuid4

from sqlmodel import Field, Relationship, SQLModel


class JobStatus(str, enum.Enum):
    PENDING = "pending"
    TRANSCRIBING = "transcribing"
    SEGMENTING = "segmenting"
    EXTRACTING_CLAIMS = "extracting_claims"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"


class VerdictLabel(str, enum.Enum):
    TRUE = "true"
    FALSE = "false"
    MISLEADING = "misleading"
    UNVERIFIED = "unverified"


class Job(SQLModel, table=True):
    id: str = Field(default_factory=lambda: uuid4().hex, primary_key=True)
    audio_path_or_url: str
    status: JobStatus = Field(default=JobStatus.PENDING)
    error_message: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    audio: Optional["Audio"] = Relationship(back_populates="job")


class Audio(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    job_id: str = Field(foreign_key="job.id", unique=True)
    transcript_path: str  # relative to DATA_DIR
    duration_seconds: float | None = None
    language: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

    job: Job = Relationship(back_populates="audio")
    segments: list["Segment"] = Relationship(back_populates="audio")


class Segment(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    audio_id: int = Field(foreign_key="audio.id")
    segment_index: int
    topic: str
    text: str
    start_sentence: int
    end_sentence: int
    created_at: datetime = Field(default_factory=datetime.utcnow)

    audio: Audio = Relationship(back_populates="segments")
    claims: list["Claim"] = Relationship(back_populates="segment")


class Claim(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    segment_id: int = Field(foreign_key="segment.id")
    text: str  # normalized factual statement
    original_quote: str  # verbatim from transcript
    created_at: datetime = Field(default_factory=datetime.utcnow)

    segment: Segment = Relationship(back_populates="claims")
    sources: list["Source"] = Relationship(back_populates="claim")
    verdict: Optional["Verdict"] = Relationship(back_populates="claim")


class Source(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    claim_id: int = Field(foreign_key="claim.id")
    url: str
    title: str
    snippet: str
    relevance_score: float
    created_at: datetime = Field(default_factory=datetime.utcnow)

    claim: Claim = Relationship(back_populates="sources")


class Verdict(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    claim_id: int = Field(foreign_key="claim.id", unique=True)
    label: VerdictLabel
    confidence: float
    explanation: str
    rounds_used: int = 1
    created_at: datetime = Field(default_factory=datetime.utcnow)

    claim: Claim = Relationship(back_populates="verdict")
