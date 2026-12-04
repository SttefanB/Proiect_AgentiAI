from captcha_crawler.handlers.base import Context, Outcome, Status


def handle(ctx: Context) -> Outcome:
    """A person decides: ask the owner for access, find another source, or drop the site."""
    # TODO: write to a review queue with the url, detection and screenshot.
    return Outcome(status=Status.DEFERRED, answer={"url": ctx.page.final_url}, reason="needs human review")
