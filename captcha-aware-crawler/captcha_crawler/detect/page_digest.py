"""Reduce a crawled page to the parts that reveal a captcha."""
import json
import re

from bs4 import BeautifulSoup

from captcha_crawler.crawler.fetch import Page

MAX_TEXT = 4_000
MAX_ITEMS = 40
MAX_ATTR = 300
KEPT_ATTRS = ("id", "class", "name", "type", "src", "alt", "title", "placeholder", "aria-label", "action")
CAPTCHA_HINT = re.compile(r"captcha|challenge|verif|robot|human|puzzle|slider", re.I)


def visible_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template", "head"]):
        tag.decompose()
    return " ".join(soup.get_text(" ").split())


def _describe(tag) -> dict[str, str]:
    out = {"tag": tag.name}
    for name in KEPT_ATTRS:
        if value := tag.get(name):
            out[name] = (" ".join(value) if isinstance(value, list) else value)[:MAX_ATTR]
    return out


def digest(page: Page) -> str:
    soup = BeautifulSoup(page.html, "html.parser")
    hinted = [
        t for t in soup.find_all(["div", "section", "span", "canvas", "label", "button"])
        if CAPTCHA_HINT.search(" ".join([t.get("id") or "", *(t.get("class") or [])]))
    ]
    text = visible_text(page.html)
    return json.dumps(
        {
            "url": page.final_url,
            "http_status": page.status,
            "title": soup.title.get_text(strip=True) if soup.title else "",
            "scripts": [s["src"][:MAX_ATTR] for s in soup.find_all("script", src=True)][:MAX_ITEMS],
            "frames": [u[:MAX_ATTR] for u in page.frame_urls][:MAX_ITEMS],
            "captcha_like_elements": [_describe(t) for t in hinted][:MAX_ITEMS],
            "form_elements": [_describe(t) for t in soup.find_all(["form", "input", "textarea", "button"])][:MAX_ITEMS],
            "images": [_describe(t) for t in soup.find_all(["img", "canvas"])][:MAX_ITEMS],
            "visible_text_length": len(text),
            "visible_text": text[:MAX_TEXT],
        },
        ensure_ascii=False,
    )
