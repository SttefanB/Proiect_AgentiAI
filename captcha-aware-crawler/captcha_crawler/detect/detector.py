"""Stage 2: rules first, LLM for whatever the rules cannot settle."""
from captcha_crawler.crawler.fetch import Page
from captcha_crawler.detect import rules
from captcha_crawler.detect.llm_classifier import classify
from captcha_crawler.detect.schema import DetectionResult
from captcha_crawler.llm import LLM


def detect(page: Page, llm: LLM, vision: bool = False) -> DetectionResult:
    return rules.detect(page) or classify(page, llm, vision)
