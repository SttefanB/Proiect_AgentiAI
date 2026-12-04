"""Stage 3: detection + site policy -> branch. Pure function, no I/O."""
from enum import Enum

from pydantic import BaseModel

from captcha_crawler.crawler.fetch import Page
from captcha_crawler.detect.schema import CaptchaType, DetectionResult


class Route(str, Enum):
    EXTRACT = "extract"
    BACKOFF = "backoff"
    ALTERNATIVE_SOURCE = "alternative_source"
    HUMAN_HANDOFF = "human_handoff"
    SKIP = "skip"


class SitePolicy(BaseModel):
    """What we may do for one site when its content is behind a captcha."""

    alternative_source: str | None = None  # official API, feed or sitemap URL
    human_handoff: bool = False
    min_confidence: float = 0.6


def route(page: Page, detection: DetectionResult, policy: SitePolicy) -> Route:
    if page.status == 429:
        return Route.BACKOFF
    if detection.confidence < policy.min_confidence:
        return Route.HUMAN_HANDOFF if policy.human_handoff else Route.SKIP
    if detection.captcha_type is CaptchaType.NONE or not detection.blocking:
        # An error page without a captcha is still not content.
        return Route.EXTRACT if 200 <= page.status < 300 else Route.SKIP
    if policy.alternative_source:
        return Route.ALTERNATIVE_SOURCE
    return Route.HUMAN_HANDOFF if policy.human_handoff else Route.SKIP
