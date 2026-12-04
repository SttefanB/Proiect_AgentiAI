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


from concurrent.futures import ThreadPoolExecutor


def _crop_3x3_tiles(img: Image.Image) -> list[tuple[int, Image.Image]]:
    """Imparte imaginea 3x3 in 9 imagini individuale numerotate 1..9."""
    w, h = img.size
    cw, ch = w / 3.0, h / 3.0
    tiles = []
    idx = 1
    for r in range(3):
        for c in range(3):
            box = (int(c * cw), int(r * ch), int((c + 1) * cw), int((r + 1) * ch))
            tiles.append((idx, img.crop(box)))
            idx += 1
    return tiles

def _denoise_if_noisy(tile_img: Image.Image, threshold: float = 10.0) -> Image.Image:
    """Detecteaza zgomotul adversarial de pe un tile si il curata cu OpenCV."""
    arr = np.array(tile_img.convert("RGB"))
    med = cv2.medianBlur(arr, 3)
    noise_score = float(np.mean(np.abs(arr.astype(np.float32) - med.astype(np.float32))))
    if noise_score > threshold:
        cleaned = cv2.fastNlMeansDenoisingColored(arr, None, 12, 12, 7, 21)
        return Image.fromarray(cleaned)
    return tile_img

def solve_click(img: Image.Image, label: str, instruction: str, vlm: VLMClient) -> dict:
    """Solver pentru grid-uri 3x3 (per-tile paralel / SoM) si click pe coordonate."""
    # 1. 3x3 cu 9 poze independente -> decupam fiecare celula si verificam in paralel
    if label == "3x3 grid selection":
        tiles = _crop_3x3_tiles(img)

        def check_tile(item: tuple[int, Image.Image]) -> tuple[int, dict]:
            idx, tile_img = item
            clean_tile = _denoise_if_noisy(tile_img)
            prompt = (
                f"Task: {instruction}\n"
                "You are looking at ONE single cropped square from that grid.\n"
                "Step 1: List ALL objects and vehicles visible in foreground, background, corners, "
                "behind other objects, or at the bottom edge (ignore noise/grain).\n"
                "Step 2: Set match=true if ANY part of the requested target is present — "
                "even if partially obscured, small, in the background, or noisy. "
                "Note: a bus, motorcycle, or fire hydrant is NOT a car.\n"
                'Return ONLY valid JSON with objects BEFORE match: '
                '{"objects": "<short list>", "match": true/false}'
            )
            res = vlm.ask_image(clean_tile, prompt, max_tokens=100)
            return idx, res

        with ThreadPoolExecutor(max_workers=9) as pool:
            results = dict(pool.map(check_tile, tiles))

        cells = [
            idx for idx in range(1, 10)
            if str(results[idx].get("match", False)).lower() == "true"
        ]
        return {"cells": cells, "per_cell": results}

    # 2. Full-image grid (o singura poza mare impartita in 3x3) -> Set-of-Mark cu context global
    if "3x3" in label or "grid" in label:
        marked = annotate_3x3_grid(img)
        prompt = (
            f"Instruction: {instruction}\n"
            "The image is a 3x3 grid with yellow cell numbers 1 to 9.\n"
            "Check every cell carefully, including background and partially visible parts of the target.\n"
            'Return ONLY valid JSON: {"cells_desc": {"1": "<short>", ..., "9": "<short>"}, "cells": [<int>]}'
        )
        return vlm.ask_image(marked, prompt, max_tokens=450)

    # 3. Celelalte clase de click (litere, forme, culori, ordine) -> coordonate (x, y)
    w, h = img.size
    prompt = (
        f"CAPTCHA type: {label}. Instruction: {instruction}\n"
        f"Image dimensions: width={w}, height={h}. "
        "Locate the target elements to click in the required order and give their center pixel coordinates (x, y). "
        'Return ONLY valid JSON: {"points": [[<x>, <y>]]}'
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