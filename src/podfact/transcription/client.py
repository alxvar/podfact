from dataclasses import dataclass
from pathlib import Path

from mistralai import Mistral

from podfact.config import Settings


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


async def transcribe_url(audio_url: str, settings: Settings) -> TranscriptResult:
    """Transcribe audio from a URL using Mistral Voxtral."""
    async with Mistral(api_key=settings.mistral_api_key) as client:
        response = await client.audio.transcriptions.complete_async(
            model="voxtral-mini-latest",
            file_url=audio_url,
            timestamp_granularities=["word"],
        )

    words = [
        WordTimestamp(text=seg.text, start=seg.start, end=seg.end)
        for seg in (response.segments or [])
    ]
    duration = response.usage.prompt_audio_seconds if response.usage else 0.0

    return TranscriptResult(text=response.text, words=words, duration_seconds=duration)


async def transcribe_file(file_path: Path, settings: Settings) -> TranscriptResult:
    """Transcribe a local audio file using Mistral Voxtral."""
    async with Mistral(api_key=settings.mistral_api_key) as client:
        with open(file_path, "rb") as f:
            response = await client.audio.transcriptions.complete_async(
                model="voxtral-mini-latest",
                file={"content": f, "file_name": file_path.name},
                timestamp_granularities=["word"],
            )

    words = [
        WordTimestamp(text=seg.text, start=seg.start, end=seg.end)
        for seg in (response.segments or [])
    ]
    duration = response.usage.prompt_audio_seconds if response.usage else 0.0

    return TranscriptResult(text=response.text, words=words, duration_seconds=duration)
