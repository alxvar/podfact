from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import httpx
from pydub import AudioSegment
from pydub.silence import detect_silence

from podfact.config import Settings
from podfact.exceptions import AudioProcessingError
from podfact.transcription.client import TranscriptResult, WordTimestamp, transcribe_file

if TYPE_CHECKING:
    from podfact.rate_limiter import RateLimiter


def check_location_type(location: str) -> str | None:
    if not location:
        return None
    try:
        result = urlparse(location)
        if all([result.scheme, result.netloc, result.scheme in {"http", "https"}]):
            return "url"
    except AttributeError:
        pass  # Not a URL format
    if Path(location).exists():
        return "path"
    return None


async def download_audio(url: str, dest: Path) -> Path:
    """Download audio file from URL to local path."""
    async with httpx.AsyncClient(follow_redirects=True) as client:
        response = await client.get(url, timeout=300.0)
        response.raise_for_status()

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(response.content)
    return dest


def get_duration_seconds(audio_path: Path) -> float:
    """Get audio duration in seconds."""
    audio = AudioSegment.from_file(audio_path)
    return len(audio) / 1000.0


def split_audio(audio_path: Path, output_dir: Path, max_chunk_minutes: int = 25) -> list[Path]:
    """Split audio file into chunks at silence points.

    Returns list of chunk file paths and their offset in seconds from the
    start of the original audio.
    """
    audio = AudioSegment.from_file(audio_path)
    total_ms = len(audio)
    max_chunk_ms = max_chunk_minutes * 60 * 1000

    if total_ms <= max_chunk_ms:
        return [audio_path]

    # Detect silence points (at least 500ms of silence, threshold -40dBFS)
    silence_ranges = detect_silence(audio, min_silence_len=500, silence_thresh=-40)

    # Build split points near chunk boundaries
    split_points = [0]
    current_target = max_chunk_ms

    while current_target < total_ms:
        # Find silence closest to target
        best_point = current_target
        best_distance = float("inf")

        for start, end in silence_ranges:
            midpoint = (start + end) // 2
            distance = abs(midpoint - current_target)
            # Only consider silence points within ±20% of target
            if distance < best_distance and distance < max_chunk_ms * 0.2:
                best_point = midpoint
                best_distance = distance

        split_points.append(best_point)
        current_target = best_point + max_chunk_ms

    split_points.append(total_ms)

    # Export chunks
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths = []
    for i in range(len(split_points) - 1):
        start_ms = split_points[i]
        end_ms = split_points[i + 1]
        chunk = audio[start_ms:end_ms]
        chunk_path = output_dir / f"chunk_{i:03d}.mp3"
        chunk.export(chunk_path, format="mp3")
        chunk_paths.append(chunk_path)

    return chunk_paths


async def transcribe_with_chunking(
    audio_path_or_url: str,
    job_id: str,
    settings: Settings,
    *,
    rate_limiter: RateLimiter | None = None,
) -> TranscriptResult:
    """Download, chunk if needed, transcribe, and stitch results.

    Returns a single TranscriptResult with timestamps adjusted to
    absolute positions in the original audio.
    """
    settings.ensure_dirs()
    chunks_dir = settings.audio_chunks_dir / job_id
    chunks_dir.mkdir(parents=True, exist_ok=True)
    download_path = chunks_dir / "original_audio"

    try:
        # Download audio
        location_type = check_location_type(audio_path_or_url)
        if location_type is None:
            raise AudioProcessingError(
                f"Audio location is not a valid URL or existing file path: {audio_path_or_url}"
            )

        try:
            if location_type == "url":
                await download_audio(audio_path_or_url, download_path)
            else:
                shutil.copy(audio_path_or_url, download_path)
        except Exception as exc:
            raise AudioProcessingError(
                f"Failed to retrieve audio from {audio_path_or_url}"
            ) from exc

        # Check duration and split if needed
        try:
            duration = get_duration_seconds(download_path)
            chunk_paths = split_audio(download_path, chunks_dir, settings.max_audio_chunk_minutes)
        except Exception as exc:
            raise AudioProcessingError(
                f"Failed to process audio file: {exc}"
            ) from exc

        if len(chunk_paths) == 1 and chunk_paths[0] == download_path:
            # No chunking needed - single file
            result = await transcribe_file(download_path, settings, rate_limiter=rate_limiter)
            return result

        # Transcribe each chunk and stitch
        all_text_parts: list[str] = []
        all_words: list[WordTimestamp] = []
        cumulative_offset = 0.0

        for chunk_path in chunk_paths:
            chunk_result = await transcribe_file(chunk_path, settings, rate_limiter=rate_limiter)

            all_text_parts.append(chunk_result.text)

            # Adjust word timestamps by cumulative offset
            for word in chunk_result.words:
                all_words.append(
                    WordTimestamp(
                        text=word.text,
                        start=word.start + cumulative_offset,
                        end=word.end + cumulative_offset,
                    )
                )

            cumulative_offset += chunk_result.duration_seconds

        return TranscriptResult(
            text=" ".join(all_text_parts),
            words=all_words,
            duration_seconds=duration,
        )
    finally:
        # Clean up temporary audio files
        if chunks_dir.exists():
            shutil.rmtree(chunks_dir)
