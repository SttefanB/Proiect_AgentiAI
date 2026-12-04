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
        grid_size: tuple[int, int] | None = None,
        has_text_input: bool = False,
        frames: list[Image.Image] | None = None,
    ) -> dict:
        if img is None:
            return {
                "prediction": {"label": "text-only", "confidence": 1.0, "agent": "text"},
                "solution": solve_text_only(page_text, self.vlm),
            }

        pred = self.classifier.predict(img)
        agent = pred["agent"]
        label = pred["label"]

        # Un camp de text pe pagina inseamna ca raspunsul se tasteaza: nu e grila, orice ar crede VLM-ul
        if has_text_input:
            grid_size = None
            if agent != "normal":
                agent = pred["agent"] = "normal"

        # Daca pagina are explicit o grila NxM (ex: 4x4), rutam sigur in solve_click
        if grid_size is not None and grid_size[0] >= 2 and grid_size[1] >= 2:
            solution = solve_click(img, label, instruction, self.vlm, grid_size=grid_size)
            pred["agent"] = "click"
            return {"prediction": pred, "solution": solution}

        if agent == "normal":
            solution = solve_normal(img, label, self.vlm, frames=frames)
        elif agent == "slider":
            if piece_img is not None:
                solution = {"dx": solve_slider_opencv(img, piece_img), "method": "opencv"}
            else:
                solution = solve_slider_vlm(img, self.vlm)
        elif agent == "rotate":
            solution = solve_rotate(img, self.vlm)
        elif agent == "click":
            solution = solve_click(img, label, instruction, self.vlm, grid_size=grid_size)
        else:
            solution = {"error": f"Unknown agent for label '{label}'"}

        return {"prediction": pred, "solution": solution}