import os
from pathlib import Path

import pytest

from podfact.config import Settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Create Settings with temporary directories and dummy API keys."""
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    return Settings(data_dir=tmp_path / "data")


class TestDefaults:
    def test_default_model(self, settings):
        assert settings.model == "mistral:mistral-medium-latest"

    def test_default_max_audio_chunk_minutes(self, settings):
        assert settings.max_audio_chunk_minutes == 25

    def test_default_segmentation_batch_size(self, settings):
        assert settings.segmentation_batch_size == 200

    def test_default_max_verification_rounds(self, settings):
        assert settings.max_verification_rounds == 3

    def test_default_max_concurrent_claims(self, settings):
        assert settings.max_concurrent_claims == 1


class TestDerivedPaths:
    def test_transcripts_dir(self, settings):
        assert settings.transcripts_dir == settings.data_dir / "transcripts"

    def test_audio_chunks_dir(self, settings):
        assert settings.audio_chunks_dir == settings.data_dir / "audio_chunks"


class TestEnsureDirs:
    def test_creates_directories(self, settings):
        assert not settings.transcripts_dir.exists()
        assert not settings.audio_chunks_dir.exists()

        settings.ensure_dirs()

        assert settings.transcripts_dir.is_dir()
        assert settings.audio_chunks_dir.is_dir()

    def test_idempotent(self, settings):
        settings.ensure_dirs()
        settings.ensure_dirs()  # Should not raise
        assert settings.transcripts_dir.is_dir()
