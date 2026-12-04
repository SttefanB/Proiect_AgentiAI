"""Labelled page snapshots: the dataset that eval/evaluate.py scores the detector on.

One JSONL row per page: {"page": <Page without screenshot>, "screenshot": <png path
relative to the JSONL, or null>, "captcha_type": ..., "blocking": ...}.
"""
import hashlib
import json
from pathlib import Path
from typing import Iterator

from captcha_crawler.crawler.fetch import Page
from captcha_crawler.detect.schema import CaptchaType


def save(page: Page, captcha_type: CaptchaType, blocking: bool, dataset: Path) -> None:
    dataset.parent.mkdir(parents=True, exist_ok=True)
    screenshot = None
    if page.screenshot:
        name = hashlib.sha1(page.screenshot).hexdigest()[:12] + ".png"
        shots = dataset.parent / "screenshots"
        shots.mkdir(exist_ok=True)
        (shots / name).write_bytes(page.screenshot)
        screenshot = f"screenshots/{name}"
    row = {
        "page": page.model_dump(exclude={"screenshot"}),
        "screenshot": screenshot,
        "captcha_type": captcha_type.value,
        "blocking": blocking,
    }
    with dataset.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load(dataset: Path) -> Iterator[tuple[Page, CaptchaType, bool]]:
    with dataset.open(encoding="utf-8") as f:
        for line in filter(str.strip, f):
            row = json.loads(line)
            page = Page.model_validate(row["page"])
            if row.get("screenshot"):
                page.screenshot = (dataset.parent / row["screenshot"]).read_bytes()
            yield page, CaptchaType(row["captcha_type"]), row["blocking"]
