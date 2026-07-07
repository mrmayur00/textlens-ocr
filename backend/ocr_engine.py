"""Tesseract OCR wrapper used by the API layer."""

from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np
import pytesseract
from pytesseract import Output


def _prepare_for_tesseract(image: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR images to RGB while leaving grayscale images intact."""
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _mean_confidence(confidences: List[str]) -> float:
    """Calculate mean confidence from Tesseract word-level confidences."""
    valid_scores = []
    for confidence in confidences:
        try:
            value = float(confidence)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            valid_scores.append(value)

    if not valid_scores:
        return 0.0
    return round(float(sum(valid_scores) / len(valid_scores)), 2)


def run_ocr(image: np.ndarray, language: str = "eng") -> Dict[str, object]:
    """Run Tesseract OCR and return text with a confidence score."""
    prepared_image = _prepare_for_tesseract(image)
    config = "--oem 3 --psm 6"

    data = pytesseract.image_to_data(
        prepared_image,
        lang=language,
        config=config,
        output_type=Output.DICT,
    )

    words = [word.strip() for word in data.get("text", []) if word and word.strip()]
    text = " ".join(words).strip()
    confidence = _mean_confidence(data.get("conf", []))

    return {
        "text": text,
        "confidence": confidence,
        "word_count": len(words),
    }


def assert_tesseract_available() -> None:
    """Raise a clear error if the Tesseract binary is not installed."""
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR binary was not found. Install Tesseract and ensure it "
            "is available on PATH, or set pytesseract.pytesseract.tesseract_cmd."
        ) from exc
