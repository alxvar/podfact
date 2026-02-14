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
    max_concurrent_claims: int = 5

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
