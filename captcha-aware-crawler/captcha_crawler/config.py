import os
from dataclasses import dataclass, field


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = _env("LLM_BASE_URL", "http://localhost:8000/v1")
    llm_model: str = _env("LLM_MODEL", "Qwen/Qwen3.5-4B")
    llm_api_key: str = _env("LLM_API_KEY", "")
    # Attach the page screenshot to the classification request. Needs a vision model.
    llm_vision: bool = field(default_factory=lambda: os.getenv("LLM_VISION", "").lower() in ("1", "true", "yes"))
    llm_timeout_s: float = 60.0
    # Identifies the crawler honestly, so site owners can allowlist or contact it.
    user_agent: str = _env("CRAWLER_USER_AGENT", "captcha-aware-crawler/0.1")
    page_timeout_ms: int = 30_000
    settle_ms: int = 2_000  # captcha widgets are injected after DOMContentLoaded
