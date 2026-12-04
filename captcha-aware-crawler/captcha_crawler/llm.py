"""LLM access. Anything with `complete(system, user, image=None) -> str` can replace ChatClient."""
import base64
from typing import Protocol

import httpx

from captcha_crawler.config import Settings


class LLM(Protocol):
    def complete(self, system: str, user: str, image: bytes | None = None) -> str: ...


class ChatClient:
    """Minimal client for an OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, settings: Settings):
        self._s = settings

    def complete(self, system: str, user: str, image: bytes | None = None) -> str:
        content: str | list = user
        if image:
            data_url = "data:image/png;base64," + base64.b64encode(image).decode()
            content = [{"type": "text", "text": user}, {"type": "image_url", "image_url": {"url": data_url}}]
        headers = {"Authorization": f"Bearer {self._s.llm_api_key}"} if self._s.llm_api_key else {}
        response = httpx.post(
            f"{self._s.llm_base_url.rstrip('/')}/chat/completions",
            headers=headers,
            timeout=self._s.llm_timeout_s,
            json={
                "model": self._s.llm_model,
                "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"] or ""
