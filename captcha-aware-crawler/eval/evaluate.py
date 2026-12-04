"""Detector accuracy per captcha type, on snapshots saved by `captcha-crawler snapshot`.

Usage: python -m eval.evaluate [eval/labelled.jsonl]
"""
import sys
from collections import defaultdict
from pathlib import Path

from captcha_crawler import snapshot
from captcha_crawler.config import Settings
from captcha_crawler.detect.detector import detect
from captcha_crawler.detect.llm_classifier import ClassificationError
from captcha_crawler.llm import LLM, ChatClient


def evaluate(dataset: Path, llm: LLM, vision: bool) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "type_ok": 0, "blocking_ok": 0, "by_rules": 0})
    for page, captcha_type, blocking in snapshot.load(dataset):
        s = stats[captcha_type.value]
        s["n"] += 1
        try:
            got = detect(page, llm, vision)
        except ClassificationError:
            continue  # counts as wrong
        s["type_ok"] += got.captcha_type is captcha_type
        s["blocking_ok"] += got.blocking == blocking
        s["by_rules"] += got.source == "rules"
    return dict(stats)


def main() -> None:
    settings = Settings()
    stats = evaluate(Path(sys.argv[1] if len(sys.argv) > 1 else "eval/labelled.jsonl"), ChatClient(settings), settings.llm_vision)
    print(f"{'type':<26}{'n':>5}{'type':>8}{'blocking':>10}{'by rules':>10}")
    for name, s in sorted(stats.items()):
        n = s["n"]
        print(f"{name:<26}{n:>5}{s['type_ok'] / n:>8.0%}{s['blocking_ok'] / n:>10.0%}{s['by_rules'] / n:>10.0%}")


if __name__ == "__main__":
    main()
