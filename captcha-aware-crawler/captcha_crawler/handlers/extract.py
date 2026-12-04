from captcha_crawler.detect.page_digest import visible_text
from captcha_crawler.handlers.base import Context, Outcome, Status


def handle(ctx: Context) -> Outcome:
    """No captcha, or one that only guards a form: the content is readable as is."""
    # TODO: replace with real content extraction.
    text = visible_text(ctx.page.html)
    return Outcome(status=Status.SUCCESS if text else Status.NO_RESULT, answer={"text": text})
