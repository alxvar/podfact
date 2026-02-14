import asyncio
import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from tavily import AsyncTavilyClient

from podfact.agents.claim_extractor import claim_extractor_agent
from podfact.debug import DebugWriter
from podfact.agents.dependencies import AgentDeps
from podfact.agents.researcher import research_agent
from podfact.agents.schemas import ResearchSource
from podfact.agents.verifier import verifier_agent
from podfact.config import Settings
from podfact.exceptions import PipelineStageError
from podfact.rate_limiter import RateLimiter
from podfact.db.models import (
    Audio,
    Claim,
    Job,
    JobStatus,
    Segment,
    Source,
    Verdict,
    VerdictLabel,
)
from podfact.transcription.audio_chunking import transcribe_with_chunking
from podfact.transcription.client import TranscriptResult, WordTimestamp
from podfact.transcription.segmentation import (
    resolve_segments,
    segment_transcript,
    split_into_sentences,
)

logger = logging.getLogger(__name__)


def _slugify(text: str, max_len: int = 40) -> str:
    """Convert text to a filesystem-safe slug."""
    import re

    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len]


async def _update_job_status(
    session: AsyncSession, job_id: str, status: JobStatus, error: str | None = None
) -> None:
    job = (await session.exec(select(Job).where(Job.id == job_id))).one()
    job.status = status
    job.updated_at = datetime.utcnow()
    if error:
        job.error_message = error
    session.add(job)
    await session.commit()


async def _research_and_verify_claim(
    claim: Claim,
    deps: AgentDeps,
    session: AsyncSession,
    *,
    debug_writer: DebugWriter | None = None,
    claim_index: int = 0,
) -> None:
    """Run the research-verification loop for a single claim."""
    all_sources: list[ResearchSource] = []
    research_guidance: str | None = None
    rounds_used = 0

    for round_num in range(1, deps.settings.max_verification_rounds + 1):
        rounds_used = round_num

        # Build researcher prompt
        if research_guidance:
            research_prompt = (
                f"Claim to verify: {claim.text}\n\n"
                f"Additional guidance: {research_guidance}"
            )
        else:
            research_prompt = f"Claim to verify: {claim.text}"

        # Research
        if deps.rate_limiter:
            research_result = await deps.rate_limiter.call_with_retry(
                lambda p=research_prompt: research_agent.run(
                    p, deps=deps, model=deps.settings.model
                )
            )
        else:
            research_result = await research_agent.run(
                research_prompt, deps=deps, model=deps.settings.model
            )

        if debug_writer:
            debug_writer.write_agent_run(
                f"03-research-claim-{claim_index:03d}-round-{round_num}.txt",
                research_result,
                header_lines={
                    "AGENT": "research_agent",
                    "CLAIM": claim.text,
                    "ROUND": str(round_num),
                },
            )

        # Accumulate sources
        all_sources.extend(research_result.output.sources)

        # Persist new sources
        for src in research_result.output.sources:
            db_source = Source(
                claim_id=claim.id,
                url=src.url,
                title=src.title,
                snippet=src.snippet,
                relevance_score=src.relevance_score,
            )
            session.add(db_source)
        await session.commit()

        # Build verifier prompt with all evidence collected so far
        evidence_text = "\n\n".join(
            f"Source {i + 1}:\n  Title: {s.title}\n  URL: {s.url}\n  Content: {s.snippet}"
            for i, s in enumerate(all_sources)
        )
        verify_prompt = (
            f"Claim: {claim.text}\n\n"
            f"Evidence ({len(all_sources)} sources):\n{evidence_text}"
        )

        # Verify
        if deps.rate_limiter:
            verify_result = await deps.rate_limiter.call_with_retry(
                lambda p=verify_prompt: verifier_agent.run(
                    p, model=deps.settings.model
                )
            )
        else:
            verify_result = await verifier_agent.run(
                verify_prompt, model=deps.settings.model
            )

        if debug_writer:
            debug_writer.write_agent_run(
                f"04-verify-claim-{claim_index:03d}-round-{round_num}.txt",
                verify_result,
                header_lines={
                    "AGENT": "verifier_agent",
                    "CLAIM": claim.text,
                    "ROUND": str(round_num),
                },
            )

        output = verify_result.output

        if not output.needs_more_research or round_num == deps.settings.max_verification_rounds:
            # Final verdict
            verdict = Verdict(
                claim_id=claim.id,
                label=VerdictLabel(output.verdict),
                confidence=output.confidence,
                explanation=output.explanation,
                rounds_used=rounds_used,
            )
            session.add(verdict)
            await session.commit()
            return

        # Continue with more research
        research_guidance = output.research_guidance

    # Should not reach here, but just in case
    verdict = Verdict(
        claim_id=claim.id,
        label=VerdictLabel.UNVERIFIED,
        confidence=0.0,
        explanation="Maximum verification rounds exceeded without reaching a verdict.",
        rounds_used=rounds_used,
    )
    session.add(verdict)
    await session.commit()


def _load_transcript_from_file(transcript_file) -> TranscriptResult:
    """Load a previously saved transcript result from JSON."""
    with transcript_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    words = [
        WordTimestamp(text=w["text"], start=w["start"], end=w["end"])
        for w in data["words"]
    ]
    return TranscriptResult(
        text=data["text"],
        words=words,
        duration_seconds=data["duration_seconds"],
    )


async def run_pipeline(
    job_id: str, settings: Settings, *, debug_dir: Path | None = None
) -> None:
    """Execute the full fact-checking pipeline for a job.

    Each step checks for existing results and skips if already completed.
    This allows resuming a failed or interrupted job without reprocessing.
    """
    settings.ensure_dirs()
    debug_writer = DebugWriter(debug_dir) if debug_dir else None
    engine = create_async_engine(settings.database_url, echo=False)
    rate_limiter = RateLimiter(
        requests_per_second=settings.mistral_requests_per_second,
        max_retries=settings.mistral_max_retries,
        base_backoff_seconds=settings.mistral_base_backoff_seconds,
        max_backoff_seconds=settings.mistral_max_backoff_seconds,
    )
    tavily_rate_limiter = RateLimiter(
        requests_per_second=settings.tavily_requests_per_minute / 60.0,
        max_retries=settings.tavily_max_retries,
        base_backoff_seconds=settings.tavily_base_backoff_seconds,
        max_backoff_seconds=settings.tavily_max_backoff_seconds,
    )

    async with AsyncSession(engine, expire_on_commit=False) as session:
        try:
            job = (await session.exec(select(Job).where(Job.id == job_id))).one()

            # --- Step 1: Transcribe ---
            transcript_path = f"transcripts/{job_id}.txt"
            transcript_file = settings.data_dir / transcript_path

            # Check if Audio record already exists in DB
            audio = (
                await session.exec(select(Audio).where(Audio.job_id == job_id))
            ).one_or_none()

            if audio and transcript_file.exists():
                # Transcript already done - load from file
                transcript_result = _load_transcript_from_file(transcript_file)
                logger.info(
                    "Job %s: Skipping transcription (already exists: %.0fs audio, %d words)",
                    job_id,
                    transcript_result.duration_seconds,
                    len(transcript_result.words),
                )
            else:
                await _update_job_status(session, job_id, JobStatus.TRANSCRIBING)
                logger.info("Job %s: Starting transcription", job_id)

                if transcript_file.exists():
                    # File exists but no DB record - load file, create record
                    transcript_result = _load_transcript_from_file(transcript_file)
                else:
                    # Fresh transcription needed
                    transcript_result = await transcribe_with_chunking(
                        job.audio_path_or_url, job_id, settings,
                        rate_limiter=rate_limiter,
                    )
                    transcript_file.parent.mkdir(parents=True, exist_ok=True)
                    with transcript_file.open("w", encoding="utf-8") as f:
                        json.dump(asdict(transcript_result), f, indent=2)

                if not audio:
                    audio = Audio(
                        job_id=job_id,
                        transcript_path=transcript_path,
                        duration_seconds=transcript_result.duration_seconds,
                    )
                    session.add(audio)
                    await session.commit()
                    await session.refresh(audio)

                logger.info(
                    "Job %s: Transcription complete (%.0fs audio, %d words)",
                    job_id,
                    transcript_result.duration_seconds,
                    len(transcript_result.words),
                )

            # --- Step 2: Segment transcript ---
            db_segments = list(
                (await session.exec(
                    select(Segment).where(Segment.audio_id == audio.id)
                    .order_by(Segment.segment_index)
                )).all()
            )

            if db_segments:
                logger.info(
                    "Job %s: Skipping segmentation (already have %d segments)",
                    job_id,
                    len(db_segments),
                )
            else:
                await _update_job_status(session, job_id, JobStatus.SEGMENTING)
                logger.info("Job %s: Segmenting transcript", job_id)

                sentences = split_into_sentences(transcript_result.text)
                batch_results = await segment_transcript(
                    transcript_result.text, settings,
                    debug_writer=debug_writer, rate_limiter=rate_limiter,
                )
                segments_data = resolve_segments(batch_results, sentences)

                for i, seg_data in enumerate(segments_data):
                    segment = Segment(
                        audio_id=audio.id,
                        segment_index=i,
                        topic=seg_data["topic"],
                        text=seg_data["text"],
                        start_sentence=seg_data["start_sentence"],
                        end_sentence=seg_data["end_sentence"],
                    )
                    session.add(segment)
                    db_segments.append(segment)

                await session.commit()
                for seg in db_segments:
                    await session.refresh(seg)

                logger.info("Job %s: Created %d segments", job_id, len(db_segments))

            # --- Step 3: Extract claims ---
            # Collect all existing claims across all segments
            all_claims: list[Claim] = []
            segments_with_claims: set[int] = set()

            for segment in db_segments:
                existing_claims = list(
                    (await session.exec(
                        select(Claim).where(Claim.segment_id == segment.id)
                    )).all()
                )
                if existing_claims:
                    all_claims.extend(existing_claims)
                    segments_with_claims.add(segment.id)

            segments_needing_extraction = [
                s for s in db_segments if s.id not in segments_with_claims
            ]

            if not segments_needing_extraction:
                logger.info(
                    "Job %s: Skipping claim extraction (already have %d claims)",
                    job_id,
                    len(all_claims),
                )
            else:
                await _update_job_status(session, job_id, JobStatus.EXTRACTING_CLAIMS)
                logger.info(
                    "Job %s: Extracting claims (%d/%d segments remaining)",
                    job_id,
                    len(segments_needing_extraction),
                    len(db_segments),
                )

                seen_claims: set[str] = {c.text.strip().lower() for c in all_claims}

                for seg_i, segment in enumerate(segments_needing_extraction):
                    prompt = (
                        f"Transcript segment (topic: {segment.topic}):\n\n"
                        f"{segment.text}"
                    )
                    result = await rate_limiter.call_with_retry(
                        lambda p=prompt: claim_extractor_agent.run(
                            p, model=settings.model
                        )
                    )

                    if debug_writer:
                        debug_writer.write_agent_run(
                            f"02-claims-segment-{segment.segment_index:03d}-{_slugify(segment.topic)}.txt",
                            result,
                            header_lines={
                                "AGENT": "claim_extractor_agent",
                                "SEGMENT": f"{segment.segment_index} - {segment.topic}",
                            },
                        )

                    for extracted in result.output.claims:
                        normalized = extracted.text.strip().lower()
                        if normalized in seen_claims:
                            continue
                        seen_claims.add(normalized)

                        claim = Claim(
                            segment_id=segment.id,
                            text=extracted.text,
                            original_quote=extracted.original_quote,
                        )
                        session.add(claim)
                        all_claims.append(claim)

                await session.commit()
                for claim in all_claims:
                    await session.refresh(claim)

                logger.info("Job %s: Total claims: %d", job_id, len(all_claims))

            # --- Step 4: Research + Verify ---
            # Find claims that don't have a verdict yet
            claims_needing_verification: list[Claim] = []
            for claim in all_claims:
                existing_verdict = (
                    await session.exec(
                        select(Verdict).where(Verdict.claim_id == claim.id)
                    )
                ).one_or_none()
                if not existing_verdict:
                    claims_needing_verification.append(claim)

            if not claims_needing_verification:
                logger.info(
                    "Job %s: Skipping verification (all %d claims already verified)",
                    job_id,
                    len(all_claims),
                )
            else:
                await _update_job_status(session, job_id, JobStatus.VERIFYING)
                logger.info(
                    "Job %s: Verifying claims (%d/%d remaining)",
                    job_id,
                    len(claims_needing_verification),
                    len(all_claims),
                )

                deps = AgentDeps(
                    tavily_client=AsyncTavilyClient(api_key=settings.tavily_api_key),
                    settings=settings,
                    rate_limiter=rate_limiter,
                    tavily_rate_limiter=tavily_rate_limiter,
                )

                semaphore = asyncio.Semaphore(settings.max_concurrent_claims)

                async def verify_with_semaphore(claim: Claim, idx: int) -> None:
                    async with semaphore:
                        # Each concurrent task gets its own session to avoid
                        # sharing a single async session across coroutines
                        # (async sessions are not safe for concurrent use).
                        async with AsyncSession(engine) as task_session:
                            try:
                                await _research_and_verify_claim(
                                    claim, deps, task_session,
                                    debug_writer=debug_writer, claim_index=idx,
                                )
                            except Exception:
                                logger.exception(
                                    "Job %s: Failed to verify claim %s", job_id, claim.id
                                )
                                verdict = Verdict(
                                    claim_id=claim.id,
                                    label=VerdictLabel.UNVERIFIED,
                                    confidence=0.0,
                                    explanation="Verification failed due to an internal error.",
                                    rounds_used=0,
                                )
                                task_session.add(verdict)
                                await task_session.commit()

                await asyncio.gather(
                    *[
                        verify_with_semaphore(c, i)
                        for i, c in enumerate(claims_needing_verification)
                    ]
                )

            # --- Done ---
            await _update_job_status(session, job_id, JobStatus.COMPLETED)
            logger.info("Job %s: Pipeline completed successfully", job_id)

        except PipelineStageError as e:
            logger.exception("Job %s: Pipeline failed", job_id)
            await _update_job_status(
                session, job_id, JobStatus.FAILED, error=str(e)
            )
            raise
        except Exception as e:
            logger.exception("Job %s: Pipeline failed", job_id)
            stage = job.status.value if job.status != JobStatus.COMPLETED else "unknown"
            await _update_job_status(
                session, job_id, JobStatus.FAILED, error=str(e)
            )
            raise PipelineStageError(stage, str(e)) from e

    await engine.dispose()
