# classifier.py
from pathlib import Path

import timm
import torch
from PIL import Image, ImageOps
from torchvision import transforms

try:
    from preprocessing import preprocess_for_classifier
except ImportError:
    def preprocess_for_classifier(img: Image.Image) -> Image.Image:
        return img.convert("RGB")


class SquarePad:
    """Completeaza imaginea pana la patrat pastrand proportiile (fara intindere)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        pad_l = (m - w) // 2
        pad_t = (m - h) // 2
        pad_r = m - w - pad_l
        pad_b = m - h - pad_t
        return ImageOps.expand(img, border=(pad_l, pad_t, pad_r, pad_b), fill=(128, 128, 128))


def normalize_label(raw: str) -> str:
    """Repara caracterele Unicode stricate la zip Windows -> unzip Linux."""
    return (
        raw.replace("├Ч", "x")
        .replace("×", "x")
        .replace("тАР", "-")
        .replace("‑", "-")
        .replace("–", "-")
        .strip()
    )


CLASS_TO_AGENT = {
    "classic character CAPTCHA": "normal",
    "distorted-word CAPTCHA": "normal",
    "arithmetic-character CAPTCHA": "normal",
    "rotation-block": "rotate",
    "sliding-block": "slider",
    "alignment sliders": "slider",
    "3x3 grid selection": "click",
    "full-image grid selection": "click",
    "3x3 jigsaw-swap selection": "click",
    "arithmetic-selection": "click",
    "brightness discrimination": "click",
    "color discrimination": "click",
    "geometric-shape recognition": "click",
    "hollow-pattern recognition": "click",
    "inverted-letter selection": "click",
    "rotated-letter selection": "click",
    "sequential-letter ordering": "click",
    "vowel selection": "click",
}


class CaptchaClassifier:
    def __init__(self, weights_path: str | Path = "artifacts/captcha_classifier_robust.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)
        self.classes: list[str] = [normalize_label(c) for c in ckpt["classes"]]
        self.img_size: int = ckpt["img_size"]

        self.model = timm.create_model(
            ckpt["model_name"], pretrained=False, num_classes=len(self.classes)
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        tf_steps = [SquarePad()] if ckpt.get("square_pad", False) else []
        tf_steps.extend([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.tf = transforms.Compose(tf_steps)

    @torch.no_grad()
    def predict(self, img: Image.Image) -> dict:
        clean_img = preprocess_for_classifier(img)
        tensor = self.tf(clean_img).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(tensor), dim=1)[0]
        conf, idx = probs.max(dim=0)
        label = self.classes[idx.item()]
        return {
            "label": label,
            "confidence": round(conf.item(), 4),
            "agent": CLASS_TO_AGENT.get(label, "unknown"),
        }