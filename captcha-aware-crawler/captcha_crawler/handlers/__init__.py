from captcha_crawler.handlers import alternative_source, backoff, extract, human_handoff, skip
from captcha_crawler.handlers.base import Handler
from captcha_crawler.router import Route

HANDLERS: dict[Route, Handler] = {
    Route.EXTRACT: extract.handle,
    Route.BACKOFF: backoff.handle,
    Route.ALTERNATIVE_SOURCE: alternative_source.handle,
    Route.HUMAN_HANDOFF: human_handoff.handle,
    Route.SKIP: skip.handle,
}
