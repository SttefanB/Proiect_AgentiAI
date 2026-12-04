# captcha-aware-crawler

Crawls a page, identifies which captcha it carries (if any) and picks a branch.
It does not solve captchas: blocked pages go to another source, a person, or are skipped.

```
fetch -> detect (rules, then LLM) -> route (detection + site policy) -> handler -> Result
```

| Route | When | Status |
|---|---|---|
| `extract` | no captcha, or it only guards a form | basic: returns visible text |
| `backoff` | HTTP 429 | stub |
| `alternative_source` | blocked, and the policy names an API/feed | stub |
| `human_handoff` | blocked or unsure, and the policy allows it | stub |
| `skip` | everything else | done |

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate   # Ubuntu: needs the python3-venv package
pip install -e '.[dev]'
playwright install chromium
pytest
```

The classifier calls any OpenAI-compatible endpoint; export the variables in `.env.example`.
To use another provider, pass an object with `complete(system, user, image=None) -> str` to `pipeline.run`.

```bash
captcha-crawler crawl https://example.com --human-handoff
```

Set `LLM_VISION=1` to attach the page screenshot to the classification request (vision models only).

## Evaluation

```bash
captcha-crawler snapshot <url> --label image_text --blocking   # appends to eval/labelled.jsonl
python -m eval.evaluate                                         # accuracy per captcha type
```

Snapshots store the page and a screenshot under `eval/screenshots/`. Check each screenshot
before trusting its label: the page you got may not show the captcha you expected.

## Where things are

- `detect/prompt.py`: the classification prompt
- `detect/schema.py`: captcha types and output schema. A new type goes here and in the prompt.
- `detect/rules.py`: vendor signatures
- `router.py`: branch logic
- `snapshot.py`, `eval/evaluate.py`: labelled pages and per-type accuracy
