import os
from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "EMPTY")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")

VIEWPORT_WIDTH = int(os.getenv("VIEWPORT_WIDTH", 1280))
VIEWPORT_HEIGHT = int(os.getenv("VIEWPORT_HEIGHT", 800))