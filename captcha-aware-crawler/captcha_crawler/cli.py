import argparse
from pathlib import Path

from captcha_crawler import snapshot
from captcha_crawler.config import Settings
from captcha_crawler.crawler.fetch import fetch
from captcha_crawler.detect.schema import CaptchaType
from captcha_crawler.pipeline import run
from captcha_crawler.router import SitePolicy


def main() -> None:
    parser = argparse.ArgumentParser(prog="captcha-crawler")
    commands = parser.add_subparsers(dest="command", required=True)

    crawl = commands.add_parser("crawl", help="crawl one url, classify its captcha and route it")
    crawl.add_argument("url")
    crawl.add_argument("--alternative-source", help="official API, feed or sitemap url for this site")
    crawl.add_argument("--human-handoff", action="store_true", help="queue blocked pages for a person")

    snap = commands.add_parser("snapshot", help="save a crawled page with its label for evaluation")
    snap.add_argument("url")
    snap.add_argument("--label", required=True, choices=[t.value for t in CaptchaType], metavar="CAPTCHA_TYPE")
    snap.add_argument("--blocking", action="store_true", help="the captcha stands in front of the content")
    snap.add_argument("--out", type=Path, default=Path("eval/labelled.jsonl"))

    args = parser.parse_args()
    if args.command == "crawl":
        policy = SitePolicy(alternative_source=args.alternative_source, human_handoff=args.human_handoff)
        print(run(args.url, policy).model_dump_json(indent=2))
    else:
        page = fetch(args.url, Settings())
        snapshot.save(page, CaptchaType(args.label), args.blocking, args.out)
        print(f"saved {page.final_url} (http {page.status}) as {args.label} to {args.out}")


if __name__ == "__main__":
    main()
