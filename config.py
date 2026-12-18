"""Process configuration. No user-supplied credentials belong in the environment."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def get_secret(key: str, default=None):
    value = os.getenv(key)
    if value:
        return value
    try:
        import streamlit as st

        return st.secrets.get(key, default)
    except (FileNotFoundError, KeyError):
        return default


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    llm_provider: str = "google"
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.6-flash"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    groq_api_key: SecretStr | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    temperature: float = 0.1
    max_tokens: int = Field(1600, ge=100, le=4096)
    max_context_length: int = Field(4000, ge=100, le=12000)
    data_path: str = str(BASE_DIR / "data" / "processed_sales_data.csv")
    sql_timeout_seconds: int = Field(8, ge=1, le=60)
    model_timeout_seconds: int = Field(20, ge=1, le=90)
    max_upload_mb: int = Field(20, ge=1, le=100)
    auth_required: bool = False
    allowed_emails: str = ""
    upload_emails: str = ""
    enable_raw_preview: bool = False


settings = Settings()
