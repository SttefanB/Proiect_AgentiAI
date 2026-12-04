from captcha_crawler.handlers.base import Context, Outcome, Status


def handle(ctx: Context) -> Outcome:
    """Use the API, feed or sitemap the site publishes."""
    # TODO: fetch ctx.policy.alternative_source through a per-source adapter.
    return Outcome(
        status=Status.DEFERRED,
        answer={"source": ctx.policy.alternative_source},
        reason="alternative source not implemented",
    )
