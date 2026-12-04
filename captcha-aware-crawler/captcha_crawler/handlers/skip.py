from captcha_crawler.handlers.base import Context, Outcome, Status


def handle(ctx: Context) -> Outcome:
    d = ctx.detection
    return Outcome(
        status=Status.NO_RESULT,
        reason=f"skipped: http={ctx.page.status} captcha={d.captcha_type.value} "
        f"blocking={d.blocking} confidence={d.confidence:.2f}",
    )
