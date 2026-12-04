"""Stage 1: load a page in a browser and capture what detection needs."""
from pydantic import BaseModel, Field

from captcha_crawler.config import Settings


class Page(BaseModel):
    url: str
    final_url: str
    status: int
    headers: dict[str, str] = Field(default_factory=dict)  # lower-cased names
    html: str
    frame_urls: list[str] = Field(default_factory=list)
    screenshot: bytes | None = Field(default=None, repr=False)


def fetch(url: str, settings: Settings) -> Page:
    # Imported here so detection and tests work without a browser installed.
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            tab = browser.new_page(user_agent=settings.user_agent)
            response = tab.goto(url, wait_until="domcontentloaded", timeout=settings.page_timeout_ms)
            tab.wait_for_timeout(settings.settle_ms)
            return Page(
                url=url,
                final_url=tab.url,
                status=response.status if response else 0,
                headers=response.headers if response else {},
                html=tab.content(),
                frame_urls=[f.url for f in tab.frames if f != tab.main_frame],
                screenshot=tab.screenshot(),
            )
        finally:
            browser.close()
