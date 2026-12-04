"""Cheap detection: vendors are recognisable from the URLs and markup they load.

Returns None when there is no vendor signature, or when several vendors match; the
LLM classifier decides those.
"""
import re

from bs4 import BeautifulSoup

from captcha_crawler.crawler.fetch import Page
from captcha_crawler.detect.page_digest import visible_text
from captcha_crawler.detect.schema import CaptchaType as T
from captcha_crawler.detect.schema import DetectionResult

# Below this much readable text, a page carrying a captcha is treated as a wall.
WALL_TEXT_CHARS = 400
WALL_STATUSES = {401, 403, 429, 503}

# Matched against script and frame URLs only: page prose may merely mention a vendor.
URL_SIGNATURES: list[tuple[T, str]] = [
    (T.TURNSTILE, r"challenges\.cloudflare\.com/turnstile"),
    (T.HCAPTCHA, r"hcaptcha\.com/"),
    (T.GEETEST_V4, r"gcaptcha4\.geetest\.com|static\.geetest\.com/v4"),
    (T.GEETEST_V3, r"api\.geetest\.com|static\.geetest\.com/static/(js|tools)"),
    (T.ARKOSE, r"arkoselabs\.com|funcaptcha\.com"),
    (T.AMAZON_WAF, r"captcha\.awswaf\.com|captcha-sdk\.awswaf\.com"),
    (T.DATADOME, r"captcha-delivery\.com"),
    (T.MTCAPTCHA, r"service\d*\.mtcaptcha\.com"),
    (T.FRIENDLY_CAPTCHA, r"friendly-?challenge|friendlycaptcha\.com"),
    (T.LEMIN, r"api\.leminnow\.com"),
    (T.KEYCAPTCHA, r"keycaptcha\.com"),
]
RECAPTCHA_URL = re.compile(r"(google\.com|recaptcha\.net)/recaptcha/", re.I)


def _recaptcha_type(soup: BeautifulSoup, urls: list[str]) -> T:
    if any("/recaptcha/enterprise" in u for u in urls):
        return T.RECAPTCHA_ENTERPRISE
    widgets = soup.select(".g-recaptcha")
    if any(w.get("data-size") == "invisible" for w in widgets):
        return T.RECAPTCHA_V2_INVISIBLE
    # v3 loads api.js?render=<sitekey>; v2 uses render=explicit or render=onload.
    if any(re.search(r"[?&]render=(?!explicit\b|onload\b)[\w-]+", u) for u in urls):
        return T.RECAPTCHA_V3
    return T.RECAPTCHA_V2


def detect(page: Page) -> DetectionResult | None:
    soup = BeautifulSoup(page.html, "html.parser")
    urls = [s["src"] for s in soup.find_all("script", src=True)]
    urls += [f["src"] for f in soup.find_all("iframe", src=True)]
    urls += page.frame_urls

    # Cloudflare marks its interstitial explicitly. It embeds Turnstile, so check it first.
    if page.headers.get("cf-mitigated") == "challenge":
        return DetectionResult(
            captcha_type=T.CLOUDFLARE_CHALLENGE, blocking=True, confidence=0.99,
            evidence=["header cf-mitigated: challenge"], source="rules",
        )

    found: dict[T, str] = {}
    for captcha_type, pattern in URL_SIGNATURES:
        if hit := next((u for u in urls if re.search(pattern, u, re.I)), None):
            found[captcha_type] = hit
    recaptcha_urls = [u for u in urls if RECAPTCHA_URL.search(u)]
    if recaptcha_urls:
        found[_recaptcha_type(soup, recaptcha_urls)] = recaptcha_urls[0]

    if len(found) != 1:
        return None
    captcha_type, hit = next(iter(found.items()))
    return DetectionResult(
        captcha_type=captcha_type,
        blocking=page.status in WALL_STATUSES or len(visible_text(page.html)) < WALL_TEXT_CHARS,
        confidence=0.95,
        evidence=[f"loads {hit[:200]}"],
        source="rules",
    )
