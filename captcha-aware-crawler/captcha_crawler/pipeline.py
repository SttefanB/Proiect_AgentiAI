"""fetch -> detect -> route -> handle, always returning one result envelope."""
from typing import Callable

from pydantic import BaseModel

from captcha_crawler.config import Settings
from captcha_crawler.crawler.fetch import Page, fetch
from captcha_crawler.detect.detector import detect
from captcha_crawler.detect.schema import DetectionResult
from captcha_crawler.handlers import HANDLERS
from captcha_crawler.handlers.base import Context, Outcome, Status
from captcha_crawler.llm import LLM, ChatClient
from captcha_crawler.router import Route, SitePolicy, route


class Result(BaseModel):
    url: str
    outcome: Outcome
    detection: DetectionResult | None = None
    route: Route | None = None


def run(
    url: str,
    policy: SitePolicy | None = None,
    settings: Settings | None = None,
    llm: LLM | None = None,
    fetcher: Callable[[str, Settings], Page] = fetch,
) -> Result:
    policy, settings = policy or SitePolicy(), settings or Settings()
    result = Result(url=url, outcome=Outcome(status=Status.FAILURE))
    stage = "fetch"
    try:
        page = fetcher(url, settings)
        stage = "detect"
        result.detection = detect(page, llm or ChatClient(settings), settings.llm_vision)
        stage = "route"
        result.route = route(page, result.detection, policy)
        stage = f"handle:{result.route.value}"
        result.outcome = HANDLERS[result.route](Context(page, result.detection, policy))
    except Exception as e:  # pipeline boundary: one bad url must not stop a batch
        result.outcome = Outcome(status=Status.FAILURE, reason=f"[{stage}] {type(e).__name__}: {e}")
    return result
