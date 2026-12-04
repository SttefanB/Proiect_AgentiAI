"""LLM detection: crawled page in, typed captcha classification out."""
import re

from pydantic import ValidationError

from captcha_crawler.crawler.fetch import Page
from captcha_crawler.detect.page_digest import digest
from captcha_crawler.detect.prompt import SCREENSHOT_NOTE, SYSTEM_PROMPT, USER_TEMPLATE
from captcha_crawler.detect.schema import Detection, DetectionResult
from captcha_crawler.llm import LLM


class ClassificationError(Exception):
    pass


def _parse(raw: str) -> Detection:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)  # reasoning models
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in reply")
    return Detection.model_validate_json(raw[start : end + 1])


def classify(page: Page, llm: LLM, vision: bool = False, attempts: int = 2) -> DetectionResult:
    image = page.screenshot if vision else None
    user = USER_TEMPLATE.format(digest=digest(page))
    if image:
        user += SCREENSHOT_NOTE
    error: Exception | None = None
    for _ in range(attempts):
        # Tell the model what was wrong: at temperature 0 a bare retry repeats itself.
        hint = f"\n\nYour previous reply was invalid: {error}\nReply with the JSON object only." if error else ""
        try:
            return DetectionResult(**_parse(llm.complete(SYSTEM_PROMPT, user + hint, image)).model_dump(), source="llm")
        except (ValidationError, ValueError) as e:
            error = e
    raise ClassificationError(f"no valid classification after {attempts} attempts: {error}")
