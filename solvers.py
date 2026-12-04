# solvers.py
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vlm_client import VLMClient

try:
    from preprocessing import preprocess_for_ocr
except ImportError:
    def preprocess_for_ocr(img: Image.Image) -> Image.Image:
        return img.convert("RGB")

DEBUG_DIR = Path("debug_runs")
DEBUG_DIR.mkdir(exist_ok=True)


def _get_font(size: int = 20):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def annotate_grid(img: Image.Image, rows: int = 3, cols: int = 3) -> Image.Image:
    """Deseneaza linii si etichete mari 1..(rows*cols) pe orice grila (3x3, 4x4, etc.)."""
    annotated = img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    cw, ch = w / float(cols), h / float(rows)
    font = _get_font(max(16, int(min(cw, ch) * 0.22)))

    for c in range(1, cols):
        draw.line([(int(c * cw), 0), (int(c * cw), h)], fill=(255, 255, 0), width=3)
    for r in range(1, rows):
        draw.line([(0, int(r * ch)), (w, int(r * ch))], fill=(255, 255, 0), width=3)

    idx = 1
    for r in range(rows):
        for c in range(cols):
            x0, y0 = int(c * cw) + 4, int(r * ch) + 4
            box_w = 34 if idx >= 10 else 26
            draw.rectangle([x0, y0, x0 + box_w, y0 + 28], fill=(0, 0, 0), outline=(255, 255, 0), width=2)
            draw.text((x0 + 6, y0 + 3), str(idx), fill=(255, 255, 0), font=font)
            idx += 1
    return annotated


def _crop_grid_tiles(img: Image.Image, rows: int = 3, cols: int = 3) -> list[tuple[int, Image.Image]]:
    """Imparte orice grila (3x3, 4x4, etc.) in imagini individuale numerotate 1..(rows*cols)."""
    w, h = img.size
    cw, ch = w / float(cols), h / float(rows)
    tiles = []
    idx = 1
    for r in range(rows):
        for c in range(cols):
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


def solve_click(
    img: Image.Image,
    label: str,
    instruction: str,
    vlm: VLMClient,
    grid_size: tuple[int, int] | None = None,
) -> dict:
    """Solver pentru grile 3x3 / 4x4 (per-tile sau Set-of-Mark) si click pe coordonate."""
    rows, cols = grid_size if grid_size else (3, 3)

    # 1. Grila 3x3 cu 9 poze independente -> descriere oarba in paralel + potrivire pe text
    if label == "3x3 grid selection" and rows == 3 and cols == 3:
        tiles = _crop_grid_tiles(img, rows=3, cols=3)

        def describe_tile(item: tuple[int, Image.Image]) -> tuple[int, str]:
            idx, tile_img = item
            clean_tile = _denoise_if_noisy(tile_img)
            prompt = (
                "Describe concisely in 1-2 sentences all visible objects, vehicles, people, "
                "structures, and street elements in this image. Include partially visible "
                "objects in the background, corners, or edges, without inventing things that are not there. "
                'Return ONLY valid JSON: {"scene": "<description>"}'
            )
            res = vlm.ask_image(clean_tile, prompt, max_tokens=90)
            return idx, str(res.get("scene") or res.get("raw", ""))

        with ThreadPoolExecutor(max_workers=9) as pool:
            descriptions = dict(pool.map(describe_tile, tiles))

        desc_block = "\n".join(f"{i}: {descriptions[i]}" for i in range(1, 10))
        match_prompt = (
            f"CAPTCHA instruction: {instruction}\n\n"
            f"Descriptions of the 9 grid tiles:\n{desc_block}\n\n"
            "Select all tile numbers (1 to 9) whose description mentions the requested target "
            "(including partially visible, background, or corner mentions). "
            "Be strict about object categories (e.g. a bus, motorcycle, or fire hydrant is NOT a car).\n"
            'Return ONLY valid JSON: {"cells": [<int>]}'
        )
        match_res = vlm.ask_text(match_prompt, max_tokens=80)
        raw_cells = match_res.get("cells", [])
        cells = [int(c) for c in raw_cells if str(c).isdigit() and 1 <= int(c) <= 9]
        return {"cells": sorted(set(cells)), "rows": 3, "cols": 3, "per_cell": descriptions}

    # 2. Orice grila full-image sau 4x4 (ex: Stop Signs) -> verificare paralela pe fiecare patrat
    if grid_size is not None or "3x3" in label or "grid" in label:
        total = rows * cols
        tiles = _crop_grid_tiles(img, rows=rows, cols=cols)

        def check_part(item: tuple[int, Image.Image]) -> tuple[int, dict]:
            idx, tile_img = item
            prompt = (
                f"CAPTCHA instruction: {instruction}\n"
                "You are inspecting ONE square tile from a CAPTCHA grid.\n"
                "Does this tile show ANY part of the requested object (red sign board, letters, colored border, or target object)?\n"
                "Ignore small blue checkmark icons in the corner, sky, houses, trees, or plain poles.\n"
                'Return ONLY valid JSON: {"what": "<3-5 words>", "contains_target": true/false}'
            )
            res = vlm.ask_image(tile_img, prompt, max_tokens=70)
            return idx, res

        with ThreadPoolExecutor(max_workers=min(16, total)) as pool:
            results = dict(pool.map(check_part, tiles))

        cells = [
            idx for idx in range(1, total + 1)
            if str(results[idx].get("contains_target", False)).lower() == "true"
        ]
        return {"cells": cells, "rows": rows, "cols": cols, "per_cell": results}
    
    # 3. Click pe coordonate libere (litere, forme, culori, ordine)
    w, h = img.size
    prompt = (
        f"CAPTCHA type: {label}. Instruction: {instruction}\n"
        f"Image dimensions: width={w}, height={h}. "
        "Locate the target elements to click in the required order and give their center pixel coordinates (x, y). "
        'Return ONLY valid JSON: {"points": [[<x>, <y>]]}'
    )
    return vlm.ask_image(img, prompt, max_tokens=300)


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


def solve_text_only(page_text: str, vlm: VLMClient) -> dict:
    """Solver pentru cele 2 clase pur text (commonsense reasoning, text-based arithmetic)."""
    prompt = (
        "Read the CAPTCHA question from the page text below and provide the short exact answer.\n"
        f"PAGE TEXT:\n{page_text[:1500]}\n\n"
        'Return ONLY valid JSON matching schema: {"answer": "<str>"}'
    )
    return vlm.ask_text(prompt)