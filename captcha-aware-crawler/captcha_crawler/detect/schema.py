from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class CaptchaType(str, Enum):
    NONE = "none"
    # Vendor widgets
    RECAPTCHA_V2 = "recaptcha_v2"
    RECAPTCHA_V2_INVISIBLE = "recaptcha_v2_invisible"
    RECAPTCHA_V3 = "recaptcha_v3"
    RECAPTCHA_ENTERPRISE = "recaptcha_enterprise"
    TURNSTILE = "turnstile"
    CLOUDFLARE_CHALLENGE = "cloudflare_challenge"
    HCAPTCHA = "hcaptcha"
    GEETEST_V3 = "geetest_v3"
    GEETEST_V4 = "geetest_v4"
    ARKOSE = "arkose"
    AMAZON_WAF = "amazon_waf"
    DATADOME = "datadome"
    MTCAPTCHA = "mtcaptcha"
    FRIENDLY_CAPTCHA = "friendly_captcha"
    LEMIN = "lemin"
    KEYCAPTCHA = "keycaptcha"
    # Custom challenges, recognised by what they ask the visitor to do
    IMAGE_TEXT = "image_text"
    TEXT_QUESTION = "text_question"
    IMAGE_CLICK = "image_click"
    IMAGE_GRID = "image_grid"
    IMAGE_ROTATE = "image_rotate"
    SLIDER = "slider"
    DRAW_AROUND = "draw_around"
    AUDIO = "audio"
    UNKNOWN = "unknown"  # a captcha is there, but it fits no type above


class Detection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    captcha_type: CaptchaType
    blocking: bool = Field(description="True when the captcha stands between the visitor and the page content")
    confidence: float = Field(ge=0, le=1)
    evidence: list[str] = Field(default_factory=list)


class DetectionResult(Detection):
    source: str  # "rules" | "llm"
