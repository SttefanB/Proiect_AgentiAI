# solvers.py
import cv2
import numpy as np
from PIL import Image

from vlm_client import VLMClient

try:
    from preprocessing import preprocess_for_ocr
except ImportError:
    def preprocess_for_ocr(img: Image.Image) -> Image.Image:
        return img.convert("RGB")


def solve_normal(img: Image.Image, label: str, vlm: VLMClient) -> dict:
    """Solver dedicat pentru classic character, distorted-word si arithmetic-character."""
    clean = preprocess_for_ocr(img)
    if "arithmetic" in label:
        prompt = (
            "Read the math expression in this CAPTCHA image and compute the exact integer result. "
            'Return ONLY valid JSON: {"expression": "...", "answer": "42"}'
        )
    else:
        prompt = (
            "Transcribe the exact characters or word shown in this CAPTCHA image. Ignore noise lines. "
            'Return ONLY valid JSON: {"answer": "..."}'
        )
    return vlm.ask_image(clean, prompt)


def solve_slider_opencv(bg_img: Image.Image, piece_img: Image.Image) -> int:
    """Gaseste offset-ul X exact in pixeli folosind Canny edges + template matching."""
    bg = cv2.cvtColor(np.array(bg_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    piece = cv2.cvtColor(np.array(piece_img.convert("RGB")), cv2.COLOR_RGB2GRAY)

    bg_edges = cv2.Canny(bg, 100, 200)
    piece_edges = cv2.Canny(piece, 100, 200)

    res = cv2.matchTemplate(bg_edges, piece_edges, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    return int(max_loc[0])


def solve_slider_vlm(img: Image.Image, vlm: VLMClient) -> dict:
    """Fallback VLM cand nu avem piesa separata de fundal (ex: alignment sliders)."""
    w, h = img.size
    prompt = (
        f"This image is {w}x{h} pixels and shows a slider/alignment CAPTCHA. "
        "Estimate the horizontal distance in pixels (dx) needed to align the piece with the gap. "
        'Return ONLY valid JSON: {"dx": 120}'
    )
    return vlm.ask_image(img, prompt)


def solve_rotate(img: Image.Image, vlm: VLMClient) -> dict:
    """Estimeaza unghiul (0..360 grade) necesar pentru a indrepta obiectul in pozitie verticala."""
    prompt = (
        "This image shows a rotation CAPTCHA. Estimate how many degrees clockwise (0 to 360) "
        "the inner object must be rotated to stand upright, and the equivalent slider_ratio (angle_deg / 360). "
        'Return ONLY valid JSON: {"angle_deg": 90, "slider_ratio": 0.25}'
    )
    return vlm.ask_image(img, prompt)


def solve_click(img: Image.Image, label: str, instruction: str, vlm: VLMClient) -> dict:
    """Solver de Visual Grounding pentru grid-uri 3x3 si click pe coordonate exacte."""
    w, h = img.size
    if "3x3" in label or "grid" in label:
        prompt = (
            f"CAPTCHA type: {label}. Instruction: {instruction}\n"
            "The image is a 3x3 grid numbered 1 to 9 (row by row, top-left is 1, bottom-right is 9). "
            'Return ONLY valid JSON with the 1-based cell indices to click: {"cells": [1, 5, 9]}'
        )
    else:
        prompt = (
            f"CAPTCHA type: {label}. Instruction: {instruction}\n"
            f"Image dimensions: width={w}, height={h}. "
            "Locate the target elements to click in the required order and give their center pixel coordinates (x, y). "
            'Return ONLY valid JSON: {"points": [[x1, y1], [x2, y2]]}'
        )
    return vlm.ask_image(img, prompt)


def solve_text_only(page_text: str, vlm: VLMClient) -> dict:
    """Solver pentru cele 2 clase pur text (commonsense reasoning, text-based arithmetic)."""
    prompt = (
        "Read the CAPTCHA question from the page text below and provide the short exact answer.\n"
        f"PAGE TEXT:\n{page_text[:1500]}\n\n"
        'Return ONLY valid JSON: {"answer": "..."}'
    )
    return vlm.ask_text(prompt)