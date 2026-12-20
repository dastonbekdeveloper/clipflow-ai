"""Application configuration backed by Pydantic Settings v2."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    APP_NAME: str = "ClipFlow AI"
    ENVIRONMENT: str = "production"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = "sqlite:///./data/clipflow.db"
    WEBHOOK_API_KEY: str = ""

    AI_PROVIDER: Literal["auto", "openai", "groq", "anthropic", "local_whisper", "mock"] = "auto"
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    WHISPER_MODEL: str = "whisper-1"
    GROQ_API_KEY: str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_MODEL: str = "claude-3-5-sonnet-20241022"
    LOCAL_WHISPER_MODEL: str = "base"

    DATA_DIR: str = "./data"
    SAMPLE_DATA_DIR: str = "./sample_data"
    N8N_WORKFLOW_PATH: str = "./n8n/clipflow_n8n_workflow.json"

    MAX_RETRIES: int = 3
    RETRY_BASE_DELAY_SEC: float = 0.5

    SLACK_WEBHOOK_URL: str = ""
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""

    AUTO_SEED_DEMO_DATA: bool = True

    MANUAL_EDIT_HOURS_PER_CLIP: float = 0.75
    EDITOR_HOURLY_RATE_USD: float = 45.0

    CLIP_VIDEO_CRF: int = 26
    CLIP_PRESET: str = "veryfast"
    MAX_CLIP_DURATION_SEC: float = 25.0

    PORT: int = 8000
    WEB_CONCURRENCY: int = 1

    @property
    def normalized_database_url(self) -> str:
        """Normalize legacy postgres:// URLs for SQLAlchemy 2.0 compatibility."""
        url = self.DATABASE_URL.strip()
        if url.startswith("postgres://"):
            return url.replace("postgres://", "postgresql://", 1)
        return url

    @property
    def data_path(self) -> Path:
        return Path(self.DATA_DIR).resolve()

    @property
    def uploads_dir(self) -> Path:
        return self.data_path / "uploads"

    @property
    def clips_dir(self) -> Path:
        return self.data_path / "clips"

    @property
    def thumbnails_dir(self) -> Path:
        return self.data_path / "thumbnails"

    @property
    def subtitles_dir(self) -> Path:
        return self.data_path / "subtitles"

    @property
    def temp_audio_dir(self) -> Path:
        return self.data_path / "audio_tmp"

    @property
    def dlq_dir(self) -> Path:
        return self.data_path / "dlq"

    @property
    def dlq_jsonl_path(self) -> Path:
        return self.dlq_dir / "dead_letter_queue.jsonl"

    @property
    def sample_data_path(self) -> Path:
        return Path(self.SAMPLE_DATA_DIR).resolve()

    @property
    def n8n_workflow_file(self) -> Path:
        return Path(self.N8N_WORKFLOW_PATH).resolve()

    def ensure_directories(self) -> None:
        """Ensure all required runtime storage directories exist."""
        for directory in (
            self.data_path,
            self.uploads_dir,
            self.clips_dir,
            self.thumbnails_dir,
            self.subtitles_dir,
            self.temp_audio_dir,
            self.dlq_dir,
            self.sample_data_path,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def is_local_whisper_available(self) -> bool:
        """Return True when optional faster-whisper package is installed locally."""
        try:
            return importlib.util.find_spec("faster_whisper") is not None
        except Exception:
            return False

    def resolve_ai_provider(self) -> str:
        """Resolve effective AI provider based on setting, API keys, and local Whisper."""
        requested = self.AI_PROVIDER.lower()
        if requested == "mock":
            return "mock"
        if requested == "openai":
            return "openai" if self.OPENAI_API_KEY.strip() else "mock"
        if requested == "groq":
            return "groq" if self.GROQ_API_KEY.strip() else "mock"
        if requested == "anthropic":
            return "anthropic" if self.ANTHROPIC_API_KEY.strip() else "mock"
        if requested == "local_whisper":
            return "local_whisper" if self.is_local_whisper_available() else "mock"
        # Auto mode: OpenAI -> Groq (free tier) -> Anthropic -> Local offline Whisper -> Mock
        if self.OPENAI_API_KEY.strip():
            return "openai"
        if self.GROQ_API_KEY.strip():
            return "groq"
        if self.ANTHROPIC_API_KEY.strip():
            return "anthropic"
        if self.is_local_whisper_available():
            return "local_whisper"
        return "mock"

    @property
    def notification_mode(self) -> str:
        """Return 'live' if Slack or Telegram credentials are configured, else 'simulator'."""
        has_slack = bool(self.SLACK_WEBHOOK_URL.strip())
        has_telegram = bool(self.TELEGRAM_BOT_TOKEN.strip() and self.TELEGRAM_CHAT_ID.strip())
        return "live" if (has_slack or has_telegram) else "simulator"


settings = Settings()


def get_settings() -> Settings:
    """Return the active settings instance (easy to override in tests)."""
    return settings
