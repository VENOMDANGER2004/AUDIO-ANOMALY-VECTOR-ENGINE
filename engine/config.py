"""All settings, read from the environment or a .env file. Nothing is hard-coded elsewhere."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True, env_ignore_empty=True)

    # 127.0.0.1, not localhost: Windows tries IPv6 first for localhost and can lose about 2 s per connection.
    database_url: str = "postgresql://admin:rootpassword@127.0.0.1:5432/anomaly_engine"
    redis_url: str = "redis://127.0.0.1:6379/0"

    # Any OpenAI-compatible endpoint works (Groq, OpenAI, vLLM, Ollama ...).
    # YOUR_API_KEY is the name version 1 used; it still works.
    llm_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("LLM_API_KEY", "GROQ_API_KEY", "YOUR_API_KEY"))
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-20b"
    llm_translate_model: str | None = None        # empty = the larger gpt-oss-120b on Groq, llm_model on any other server
    llm_reasoning_effort: Literal["none", "low", "medium", "high"] = "low"      # "none" = do not send the option
    llm_timeout_s: float = 30.0

    model_dir: Path = Path("models")
    data_dir: Path = Path("downloads")
    threads: int = Field(0, ge=0, description="CPU threads per model, 0 = all cores")

    max_audio_minutes: int = Field(240, ge=1)
    max_upload_mb: int = Field(500, ge=1)
    fdr: float = Field(0.10, gt=0, lt=1, description="Target share of false alarms among flagged anomalies")
    calibration_file: Path = Path(__file__).with_name("calibration.npz")


@lru_cache
def settings() -> Settings:
    return Settings()
