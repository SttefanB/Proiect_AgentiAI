from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, Field

from captcha_crawler.crawler.fetch import Page
from captcha_crawler.detect.schema import DetectionResult
from captcha_crawler.router import SitePolicy


class Status(str, Enum):
    SUCCESS = "SUCCESS"
    NO_RESULT = "NO_RESULT"
    DEFERRED = "DEFERRED"  # retry later or waiting for a person
    FAILURE = "FAILURE"


class Outcome(BaseModel):
    status: Status
    answer: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


@dataclass(frozen=True)
class Context:
    page: Page
    detection: DetectionResult
    policy: SitePolicy


Handler = Callable[[Context], Outcome]
