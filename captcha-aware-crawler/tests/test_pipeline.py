import json

import pytest

from captcha_crawler import snapshot
from captcha_crawler.config import Settings
from captcha_crawler.crawler.fetch import Page
from captcha_crawler.detect import rules
from captcha_crawler.detect.llm_classifier import classify
from captcha_crawler.detect.schema import CaptchaType as T
from captcha_crawler.handlers import HANDLERS
from captcha_crawler.handlers.base import Status
from captcha_crawler.pipeline import run
from captcha_crawler.router import Route, SitePolicy

ARTICLE = "<p>" + "Readable content. " * 50 + "</p>"


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.calls, self.images = list(replies), [], []

    def complete(self, system, user, image=None):
        self.calls.append(user)
        self.images.append(image)
        return self.replies.pop(0)


def page(html, status=200, **kw):
    return Page(url="https://example.com", final_url="https://example.com", status=status, html=html, **kw)


def script(src):
    return f'<script src="{src}"></script>'


def reply(captcha_type, blocking=True, confidence=0.9):
    return json.dumps({"captcha_type": captcha_type, "blocking": blocking, "confidence": confidence, "evidence": []})


def crawl(p, *replies, policy=None):
    llm = FakeLLM(*replies)
    return run(p.url, policy=policy, llm=llm, fetcher=lambda url, settings: p), llm


@pytest.mark.parametrize("html, expected", [
    (script("https://www.google.com/recaptcha/api.js"), T.RECAPTCHA_V2),
    (script("https://www.google.com/recaptcha/api.js?onload=cb&render=explicit"), T.RECAPTCHA_V2),
    (script("https://www.google.com/recaptcha/api.js?render=6Lc_key"), T.RECAPTCHA_V3),
    (script("https://www.google.com/recaptcha/enterprise.js?render=6Lc_key"), T.RECAPTCHA_ENTERPRISE),
    (script("https://www.google.com/recaptcha/api.js") + '<div class="g-recaptcha" data-size="invisible"></div>',
     T.RECAPTCHA_V2_INVISIBLE),
    (script("https://challenges.cloudflare.com/turnstile/v0/api.js"), T.TURNSTILE),
    (script("https://static.geetest.com/v4/gt4.js"), T.GEETEST_V4),
    (script("https://static.geetest.com/static/js/gt.0.4.9.js"), T.GEETEST_V3),
])
def test_rules_recognise_vendors(html, expected):
    assert rules.detect(page(html)).captcha_type is expected


def test_rules_defer_when_unsure():
    assert rules.detect(page("<p>An article about hcaptcha.com/ and others</p>")) is None
    two = script("https://js.hcaptcha.com/1/api.js") + script("https://challenges.cloudflare.com/turnstile/v0/api.js")
    assert rules.detect(page(two)) is None


def test_captcha_on_a_form_does_not_stop_extraction():
    result, llm = crawl(page(script("https://js.hcaptcha.com/1/api.js") + ARTICLE))
    assert result.route is Route.EXTRACT and result.outcome.status is Status.SUCCESS
    assert llm.calls == []


def test_cloudflare_interstitial_is_skipped():
    result, _ = crawl(page("Just a moment...", status=403, headers={"cf-mitigated": "challenge"}))
    assert result.detection.captcha_type is T.CLOUDFLARE_CHALLENGE
    assert result.route is Route.SKIP


@pytest.mark.parametrize("policy, expected", [
    (SitePolicy(), Route.SKIP),
    (SitePolicy(human_handoff=True), Route.HUMAN_HANDOFF),
    (SitePolicy(human_handoff=True, alternative_source="https://example.com/api"), Route.ALTERNATIVE_SOURCE),
])
def test_blocked_page_follows_site_policy(policy, expected):
    result, _ = crawl(page("<img src=c.png><input name=code>"), reply("image_text"), policy=policy)
    assert result.detection.source == "llm" and result.route is expected


def test_rate_limit_backs_off():
    result, _ = crawl(page("slow down", status=429, headers={"retry-after": "30"}), reply("none", False))
    assert result.route is Route.BACKOFF and result.outcome.answer["retry_after"] == "30"


def test_error_page_is_not_extracted():
    assert crawl(page("not found", status=404), reply("none", False))[0].route is Route.SKIP


def test_invalid_reply_is_retried_with_the_error():
    result, llm = crawl(page("<p>x</p>"), reply("banana"), "<think>{hm}</think>```json\n" + reply("slider") + "\n```")
    assert result.detection.captcha_type is T.SLIDER
    assert "previous reply was invalid" in llm.calls[1]


def test_failure_names_the_stage():
    result, _ = crawl(page("<p>x</p>"), "nope", "nope")
    assert result.outcome.status is Status.FAILURE and result.outcome.reason.startswith("[detect]")


def test_every_route_has_a_handler():
    assert set(HANDLERS) == set(Route)


def test_screenshot_reaches_the_model_only_with_vision():
    p = page("<canvas></canvas>", screenshot=b"png-bytes")
    off, on = FakeLLM(reply("slider")), FakeLLM(reply("slider"))
    classify(p, off)
    classify(p, on, vision=True)
    assert off.images == [None] and on.images == [b"png-bytes"]
    assert "screenshot" in on.calls[0] and "screenshot" not in off.calls[0]


def test_chat_client_sends_the_image(monkeypatch):
    import httpx
    from captcha_crawler.llm import ChatClient

    sent = {}

    def post(url, **kw):
        sent.update(kw["json"], url=url)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    assert ChatClient(Settings(llm_base_url="http://llm/v1/")).complete("s", "u", b"\x89PNG") == "ok"
    text, image = sent["messages"][1]["content"]
    assert sent["url"] == "http://llm/v1/chat/completions" and text == {"type": "text", "text": "u"}
    assert image["image_url"]["url"] == "data:image/png;base64,iVBORw=="


def test_snapshot_round_trip_feeds_evaluation(tmp_path):
    from eval.evaluate import evaluate

    dataset = tmp_path / "labelled.jsonl"
    snapshot.save(page(script("https://js.hcaptcha.com/1/api.js") + ARTICLE, screenshot=b"\x89PNG\xff"), T.HCAPTCHA, False, dataset)
    snapshot.save(page("<canvas></canvas>", screenshot=b"\x89PNG\x00"), T.SLIDER, True, dataset)
    loaded = list(snapshot.load(dataset))
    assert [(t, b, p.screenshot) for p, t, b in loaded] == [(T.HCAPTCHA, False, b"\x89PNG\xff"), (T.SLIDER, True, b"\x89PNG\x00")]

    llm = FakeLLM(reply("image_rotate"))
    stats = evaluate(dataset, llm, vision=True)
    assert stats["hcaptcha"] == {"n": 1, "type_ok": 1, "blocking_ok": 1, "by_rules": 1}
    assert stats["slider"] == {"n": 1, "type_ok": 0, "blocking_ok": 1, "by_rules": 0}
    assert llm.images == [b"\x89PNG\x00"]
