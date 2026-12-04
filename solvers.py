# solvers.py
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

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


def _isolate_dark_text(img: Image.Image) -> tuple[Image.Image | None, int]:
    """Sterge liniile colorate din fundal (pastreaza doar cerneala inchisa) si numara caracterele.

    Returneaza (imagine curatata, nr. caractere) sau (None, 0) daca imaginea nu are text inchis pe fond deschis.
    """
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    brightest = arr.max(axis=2)  # liniile colorate au macar un canal luminos; cerneala neagra nu
    ink = (brightest < 90).astype(np.uint8) * 255
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    coverage = float(ink.mean()) / 255.0
    if not 0.03 <= coverage <= 0.6:
        return None, 0

    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    chars = sum(
        1 for i in range(1, n)
        if stats[i, cv2.CC_STAT_HEIGHT] > 0.3 * h and stats[i, cv2.CC_STAT_AREA] > 0.004 * h * w
    )

    # Rampa lina (nu binarizare dura), ca literele sa ramana netede pentru VLM
    soft = np.clip((brightest.astype(np.float32) - 60.0) / 80.0, 0.0, 1.0) * 255.0
    soft = cv2.GaussianBlur(soft.astype(np.uint8), (3, 3), 0)
    return Image.fromarray(soft).convert("RGB"), chars


# Caractere pe care VLM-ul le incurca des in fonturi distorsionate (in ordinea probabilitatii)
_CONFUSABLE = {
    "O": "D0QCU", "D": "O0BP", "0": "ODQ", "Q": "O0G", "C": "GO", "G": "C6Q", "U": "VO",
    "S": "5Z8", "Z": "S27", "5": "S", "2": "Z", "8": "BS", "B": "8DRE", "3": "B8",
    "I": "L1TJ", "L": "I1", "1": "IL7", "T": "I7F", "7": "T1Z", "J": "I",
    "F": "EPT", "E": "FB", "P": "RFD", "R": "PKA", "K": "RX", "X": "KY", "Y": "VX", "V": "UYW",
    "N": "MHW", "M": "NW", "W": "MNV", "H": "NAM", "A": "RH4", "4": "A", "6": "GB", "9": "GQ",
}


def _expand_candidates(ranked: list[str], answers: list[str], limit: int = 40) -> list[str]:
    """Adauga variante pentru literele nesigure, pornind de la cea mai buna citire.

    O pozitie e nesigura daca citirile VLM-ului nu sunt de acord acolo; alternativele vin intai din
    citirile insesi, apoi din tabelul de caractere usor de confundat (ex: O <-> D).
    """
    base = ranked[0]
    same_len = [a for a in answers if len(a) == len(base)]

    # Pentru fiecare pozitie: literele vazute de celelalte citiri si cat de des au contrazis baza
    seen_alts: list[list[str]] = []
    disagreement: list[int] = []
    for i, ch in enumerate(base):
        others = [a[i] for a in same_len if a[i].upper() != ch.upper()]
        by_votes = sorted(dict.fromkeys(others), key=lambda c: -others.count(c))
        seen_alts.append(by_votes)
        disagreement.append(len(others))

    def swap(text: str, i: int, alt: str) -> str:
        return text[:i] + (alt.lower() if text[i].islower() else alt) + text[i + 1:]

    positions = sorted(range(len(base)), key=lambda i: -disagreement[i])  # cele mai nesigure intai
    out = list(ranked[:1])

    # 1. O singura litera inlocuita cu ce au vazut celelalte citiri
    for i in positions:
        out += [swap(base, i, alt) for alt in seen_alts[i]]
    # 2. Restul citirilor brute
    out += ranked[1:]
    # 3. O singura litera inlocuita cu un caracter usor de confundat (prima alternativa peste tot, apoi a doua...)
    table = [_CONFUSABLE.get(ch.upper(), "") for ch in base]
    for rank in range(max((len(t) for t in table), default=0)):
        out += [swap(base, i, table[i][rank]) for i in positions if rank < len(table[i])]
    # 4. Doua litere inlocuite simultan cu ce au vazut celelalte citiri
    for n, i in enumerate(positions):
        for j in positions[n + 1:]:
            out += [swap(swap(base, i, a), j, b) for a in seen_alts[i] for b in seen_alts[j]]

    return list(dict.fromkeys(out))[:limit]


def solve_normal(img: Image.Image, label: str, vlm: VLMClient) -> dict:
    """Solver dedicat pentru classic character, distorted-word si arithmetic-character."""
    if "arithmetic" in label:
        prompt = (
            "Read the math expression in this CAPTCHA image and compute the exact integer result. "
            'Return ONLY valid JSON matching schema: {"expression": "<str>", "answer": "<int_str>"}'
        )
        return vlm.ask_image(preprocess_for_ocr(img), prompt)

    plain_prompt = (
        "Transcribe the exact characters or word shown in this CAPTCHA image. "
        "Ignore noise lines and small icons in the corners. "
        'Return ONLY valid JSON matching schema: {"answer": "<str>"}'
    )
    soft, n_chars = _isolate_dark_text(img)

    # Mai multe variante (imagine + prompt) in paralel; raspunsurile devin candidati pentru reincercari
    variants: list[tuple[Image.Image, str]] = []
    if soft is not None:
        if 3 <= n_chars <= 10:
            counted_prompt = (
                f"This CAPTCHA image contains exactly {n_chars} wavy, distorted characters "
                "(letters A-Z or digits). Transcribe them left to right. "
                "Ignore background lines and corner icons. "
                'Return ONLY valid JSON: {"answer": "<str>"}'
            )
            variants.append((soft, counted_prompt))
            variants.append((img, counted_prompt))
        variants.append((soft, plain_prompt))
    variants.append((img, plain_prompt))
    variants.append((preprocess_for_ocr(img), plain_prompt))

    def read(item: tuple[Image.Image, str]) -> str:
        try:
            res = vlm.ask_image(item[0], item[1], max_tokens=60)
        except Exception:
            return ""
        return re.sub(r"\s+", "", str(res.get("answer", "")))

    with ThreadPoolExecutor(max_workers=len(variants)) as pool:
        answers = [a for a in pool.map(read, variants) if a]
    if not answers:
        return {"answer": "", "candidates": []}

    # Ordonam: intai raspunsurile cu lungimea corecta, apoi cele mai votate, apoi ordinea variantelor
    unique = list(dict.fromkeys(answers))
    unique.sort(key=lambda a: (
        0 if (n_chars and len(a) == n_chars) else 1,
        -sum(1 for x in answers if x.upper() == a.upper()),
        answers.index(a),
    ))
    candidates = _expand_candidates(unique, answers)
    return {"answer": candidates[0], "candidates": candidates, "n_chars": n_chars}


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