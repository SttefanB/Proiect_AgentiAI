# vlm_client.py
import base64
import io
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

load_dotenv()


class VLMClient:
    def __init__(self):
        base_url = os.getenv("LLM_BASE_URL")
        if not base_url:
            raise ValueError("LLM_BASE_URL lipseste din .env")
        self.client = OpenAI(
            base_url=base_url,
            api_key=os.getenv("LLM_API_KEY", "EMPTY"),
            timeout=60.0,
        )
        self.model = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")

    @staticmethod
    def _to_data_url(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    @staticmethod
    def _extract_json(text: str) -> dict:
        cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return {"raw": cleaned}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"raw": cleaned}

    def ask_image(self, img: Image.Image, prompt: str, max_tokens: int = 256) -> dict:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": self._to_data_url(img)}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return self._extract_json(resp.choices[0].message.content or "")

    def ask_text(self, prompt: str, max_tokens: int = 256) -> dict:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return self._extract_json(resp.choices[0].message.content or "")