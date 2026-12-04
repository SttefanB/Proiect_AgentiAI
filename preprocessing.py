# preprocessing.py
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr).convert("RGB")
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def preprocess_for_classifier(img: Image.Image) -> Image.Image:
    """Elimina zgomotul pastrand culorile si structura pentru clasificatorul ConvNeXt."""
    bgr = pil_to_bgr(img)
    # Filtru bilateral: netezeste zgomotul de fundal, dar pastreaza muchiile clare
    denoised = cv2.bilateralFilter(bgr, d=5, sigmaColor=50, sigmaSpace=50)
    # Normalizare contrast pe canalul de luminanta (CLAHE in LAB)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    merged = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
    clean = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return bgr_to_pil(clean)


def preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """Elimina zgomotul puternic (puncte/linii) pentru captcha-uri cu caractere (Normal, MT)."""
    bgr = pil_to_bgr(img)
    # Upscale 2x pentru ca caracterele mici/distorsionate sa fie mai clare
    bgr = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Median blur elimina zgomotul tip sare-si-piper / linii subtiri
    denoised = cv2.medianBlur(gray, 3)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    # Binarizare adaptiva + deschidere morfologica pentru curatarea pixelilor izolati
    thresh = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4
    )
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    return bgr_to_pil(cleaned)


def save_before_after(image_path: str | Path, out_path: str | Path, mode: str = "ocr") -> None:
    """Genereaza o imagine inainte/dupa pentru prezentare."""
    orig = Image.open(image_path).convert("RGB")
    proc = preprocess_for_ocr(orig) if mode == "ocr" else preprocess_for_classifier(orig)
    proc = proc.resize(orig.size)
    combined = Image.new("RGB", (orig.width * 2 + 10, orig.height), (255, 255, 255))
    combined.paste(orig, (0, 0))
    combined.paste(proc, (orig.width + 10, 0))
    combined.save(out_path)