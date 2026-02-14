from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys
    mistral_api_key: str
    tavily_api_key: str

    # LLM model
    model: str = "mistral:mistral-medium-latest"

    # Database
    database_url: str = "sqlite+aiosqlite:///.local/podfact.db"

    # Local file storage
    data_dir: Path = Path("data")

    # Audio chunking
    max_audio_chunk_minutes: int = 25

    # Transcript segmentation
    segmentation_batch_size: int = 200  # max sentences per LLM segmentation call

    # Research-verification loop
    max_verification_rounds: int = 3
    max_concurrent_claims: int = 1

    # Rate limiting — Mistral
    mistral_requests_per_second: float = 1.0
    mistral_max_retries: int = 5
    mistral_base_backoff_seconds: float = 2.0
    mistral_max_backoff_seconds: float = 60.0

    # Rate limiting — Tavily
    tavily_requests_per_minute: float = 100.0  # dev tier default
    tavily_max_retries: int = 5
    tavily_base_backoff_seconds: float = 2.0
    tavily_max_backoff_seconds: float = 60.0

    @property
    def transcripts_dir(self) -> Path:
        return self.data_dir / "transcripts"

    @property
    def audio_chunks_dir(self) -> Path:
        return self.data_dir / "audio_chunks"

    def ensure_dirs(self) -> None:
        """Create data directories if they don't exist."""
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
        self.audio_chunks_dir.mkdir(parents=True, exist_ok=True)
