from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mistralai import Mistral

from podfact.config import Settings
from podfact.exceptions import TranscriptionError

if TYPE_CHECKING:
    from podfact.rate_limiter import RateLimiter


@dataclass
class WordTimestamp:
    text: str
    start: float
    end: float


@dataclass
class TranscriptResult:
    text: str
    words: list[WordTimestamp]
    duration_seconds: float


async def transcribe_url(
    audio_url: str,
    settings: Settings,
    *,
    rate_limiter: RateLimiter | None = None,
) -> TranscriptResult:
    """Transcribe audio from a URL using Mistral Voxtral."""

    async def _do_call():
        async with Mistral(api_key=settings.mistral_api_key) as client:
            return await client.audio.transcriptions.complete_async(
                model="voxtral-mini-latest",
                file_url=audio_url,
                timestamp_granularities=["word"],
            )

    try:
        if rate_limiter:
            response = await rate_limiter.call_with_retry(_do_call)
        else:
            response = await _do_call()
    except TranscriptionError:
        raise
    except Exception as exc:
        raise TranscriptionError(f"Transcription failed for URL: {audio_url}") from exc

    words = [
        WordTimestamp(text=seg.text, start=seg.start, end=seg.end)
        for seg in (response.segments or [])
    ]
    duration = response.usage.prompt_audio_seconds if response.usage else 0.0

    return TranscriptResult(text=response.text, words=words, duration_seconds=duration)


async def transcribe_file(
    file_path: Path,
    settings: Settings,
    *,
    rate_limiter: RateLimiter | None = None,
) -> TranscriptResult:
    """Transcribe a local audio file using Mistral Voxtral."""

    async def _do_call():
        async with Mistral(api_key=settings.mistral_api_key) as client:
            with open(file_path, "rb") as f:
                return await client.audio.transcriptions.complete_async(
                    model="voxtral-mini-latest",
                    file={"content": f, "file_name": file_path.name},
                    timestamp_granularities=["word"],
                )

    try:
        if rate_limiter:
            response = await rate_limiter.call_with_retry(_do_call)
        else:
            response = await _do_call()
    except TranscriptionError:
        raise
    except Exception as exc:
        raise TranscriptionError(f"Transcription failed for file: {file_path}") from exc

    words = [
        WordTimestamp(text=seg.text, start=seg.start, end=seg.end)
        for seg in (response.segments or [])
    ]
    duration = response.usage.prompt_audio_seconds if response.usage else 0.0

    return TranscriptResult(text=response.text, words=words, duration_seconds=duration)
