# solvers.py
import cv2
import numpy as np
from PIL import Image, ImageDraw

from vlm_client import VLMClient

try:
    from preprocessing import preprocess_for_ocr
except ImportError:
    def preprocess_for_ocr(img: Image.Image) -> Image.Image:
        return img.convert("RGB")


def annotate_3x3_grid(img: Image.Image) -> Image.Image:
    """Deseneaza linii 3x3 si etichete clare 1..9 pe imagine (Set-of-Mark)."""
    annotated = img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    cw, ch = w / 3.0, h / 3.0

    # Linii de separare
    for i in (1, 2):
        draw.line([(int(i * cw), 0), (int(i * cw), h)], fill=(255, 255, 0), width=3)
        draw.line([(0, int(i * ch)), (w, int(i * ch))], fill=(255, 255, 0), width=3)

    # Etichete 1..9 in coltul stanga-sus al fiecarei celule
    idx = 1
    for r in range(3):
        for c in range(3):
            x0, y0 = int(c * cw) + 4, int(r * ch) + 4
            draw.rectangle([x0, y0, x0 + 26, y0 + 26], fill=(0, 0, 0), outline=(255, 255, 0), width=2)
            draw.text((x0 + 8, y0 + 6), str(idx), fill=(255, 255, 0))
            idx += 1
    return annotated


def solve_normal(img: Image.Image, label: str, vlm: VLMClient) -> dict:
    """Solver dedicat pentru classic character, distorted-word si arithmetic-character."""
    clean = preprocess_for_ocr(img)
    if "arithmetic" in label:
        prompt = (
            "Read the math expression in this CAPTCHA image and compute the exact integer result. "
            'Return ONLY valid JSON matching schema: {"expression": "<str>", "answer": "<int_str>"}'
        )
    else:
        prompt = (
            "Transcribe the exact characters or word shown in this CAPTCHA image. Ignore noise lines. "
            'Return ONLY valid JSON matching schema: {"answer": "<str>"}'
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
        'Return ONLY valid JSON matching schema: {"dx": <int>}'
    )
    return vlm.ask_image(img, prompt)


def solve_rotate(img: Image.Image, vlm: VLMClient) -> dict:
    """Estimeaza unghiul (0..360 grade) necesar pentru a indrepta obiectul in pozitie verticala."""
    prompt = (
        "This image shows a rotation CAPTCHA. Estimate how many degrees clockwise (0 to 360) "
        "the inner object must be rotated to stand upright, and slider_ratio = angle_deg / 360. "
        'Return ONLY valid JSON matching schema: {"angle_deg": <int>, "slider_ratio": <float>}'
    )
    return vlm.ask_image(img, prompt)


def solve_click(img: Image.Image, label: str, instruction: str, vlm: VLMClient) -> dict:
    """Solver de Visual Grounding pentru grid-uri 3x3 (cu Set-of-Mark) si click pe coordonate."""
    if "3x3" in label or "grid" in label:
        marked = annotate_3x3_grid(img)
        prompt = (
            f"Instruction: {instruction}\n"
            "The image is a 3x3 grid where each cell is labeled with a yellow number 1 to 9.\n"
            "Step 1: Briefly name the main object(s) in each cell 1 through 9.\n"
            "Step 2: List ONLY the cell numbers that match the instruction.\n"
            'Return ONLY valid JSON matching schema: {"cells_desc": {"1": "<short>", ..., "9": "<short>"}, "cells": [<int>]}'
        )
        return vlm.ask_image(marked, prompt, max_tokens=450)

    w, h = img.size
    prompt = (
        f"CAPTCHA type: {label}. Instruction: {instruction}\n"
        f"Image dimensions: width={w}, height={h}. "
        "Locate the target elements to click in the required order and give their center pixel coordinates (x, y). "
        'Return ONLY valid JSON matching schema: {"points": [[<x>, <y>]]}'
    )
    return vlm.ask_image(img, prompt, max_tokens=300)


def solve_text_only(page_text: str, vlm: VLMClient) -> dict:
    """Solver pentru cele 2 clase pur text (commonsense reasoning, text-based arithmetic)."""
    prompt = (
        "Read the CAPTCHA question from the page text below and provide the short exact answer.\n"
        f"PAGE TEXT:\n{page_text[:1500]}\n\n"
        'Return ONLY valid JSON matching schema: {"answer": "<str>"}'
    )
    return vlm.ask_text(prompt)