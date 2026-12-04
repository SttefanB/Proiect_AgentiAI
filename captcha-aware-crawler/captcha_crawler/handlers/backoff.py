from captcha_crawler.handlers.base import Context, Outcome, Status


def handle(ctx: Context) -> Outcome:
    """We are going too fast for this site."""
    # TODO: persist a per-host delay, parse Retry-After and reschedule the url.
    return Outcome(
        status=Status.DEFERRED,
        answer={"retry_after": ctx.page.headers.get("retry-after")},
        reason="rate limited",
    )
