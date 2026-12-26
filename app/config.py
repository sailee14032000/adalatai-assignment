from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://postgres:postgres@db:5432/orchestrator"
    ml_base_url: str = "http://mock-ml:8001"
    upload_dir: str = "/data/uploads"
    max_upload_bytes: int = 20 * 1024 * 1024
    max_pdf_pages: int = 100
    ml_timeout_seconds: float = 30.0
    ml_max_attempts: int = 5
    job_lease_seconds: int = 60
    worker_poll_seconds: float = 0.25


@lru_cache
def get_settings() -> Settings:
    return Settings()
