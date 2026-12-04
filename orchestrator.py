# orchestrator.py
from pathlib import Path
from PIL import Image

from classifier import CaptchaClassifier
from solvers import (
    solve_click,
    solve_normal,
    solve_rotate,
    solve_slider_opencv,
    solve_slider_vlm,
    solve_text_only,
)
from vlm_client import VLMClient


class CaptchaOrchestrator:
    def __init__(self, weights_path: str | Path = "artifacts/captcha_classifier_robust.pt"):
        self.classifier = CaptchaClassifier(weights_path=weights_path)
        self.vlm = VLMClient()

    def dispatch(
        self,
        img: Image.Image | None,
        instruction: str = "",
        page_text: str = "",
        piece_img: Image.Image | None = None,
    ) -> dict:
        # 1. Cazul pur text (0 imagini)
        if img is None:
            return {
                "prediction": {"label": "text-only", "confidence": 1.0, "agent": "text"},
                "solution": solve_text_only(page_text, self.vlm),
            }

        # 2. Clasificare cu ConvNeXt-Tiny robust
        pred = self.classifier.predict(img)
        agent = pred["agent"]
        label = pred["label"]

        # 3. Rutare catre solverul specializat
        if agent == "normal":
            solution = solve_normal(img, label, self.vlm)
        elif agent == "slider":
            if piece_img is not None:
                solution = {"dx": solve_slider_opencv(img, piece_img), "method": "opencv"}
            else:
                solution = solve_slider_vlm(img, self.vlm)
        elif agent == "rotate":
            solution = solve_rotate(img, self.vlm)
        elif agent == "click":
            solution = solve_click(img, label, instruction, self.vlm)
        else:
            solution = {"error": f"Unknown agent for label '{label}'"}

        return {"prediction": pred, "solution": solution}