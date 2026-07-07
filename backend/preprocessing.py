"""Image preprocessing helpers for improving OCR quality.

Each step is intentionally small and composable so the API can explain which
operations were applied when running the enhanced OCR pipeline.
"""

from __future__ import annotations

import base64
from typing import Dict, List, Tuple

import cv2
import numpy as np


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/RGB image to grayscale.

    Tesseract works best when the text/background signal is simple. Grayscale
    removes color information that is usually irrelevant for printed text OCR.
    """
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def reduce_noise(image: np.ndarray) -> np.ndarray:
    """Reduce speckle and compression noise before thresholding.

    Non-local means denoising preserves edges better than a heavy blur, which
    helps keep character strokes intact while removing noisy pixels.
    """
    if len(image.shape) != 2:
        image = convert_to_grayscale(image)
    return cv2.fastNlMeansDenoising(
        image,
        None,
        h=12,
        templateWindowSize=7,
        searchWindowSize=21,
    )


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Improve local contrast using CLAHE.

    CLAHE brightens faint letters and evens out shadows without over-amplifying
    the whole image, which is useful for phone photos and scans with uneven
    lighting.
    """
    if len(image.shape) != 2:
        image = convert_to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def _image_contrast(image: np.ndarray) -> float:
    """Return a simple contrast score based on grayscale standard deviation."""
    if len(image.shape) != 2:
        image = convert_to_grayscale(image)
    return float(np.std(image))


def threshold_image(image: np.ndarray) -> Tuple[np.ndarray, str]:
    """Binarize text using adaptive thresholding or Otsu based on contrast.

    Otsu works well when foreground and background are clearly separable.
    Adaptive thresholding is better for shadows or uneven lighting, so this
    function chooses it when contrast is low.
    """
    if len(image.shape) != 2:
        image = convert_to_grayscale(image)

    contrast = _image_contrast(image)
    if contrast < 45:
        thresholded = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )
        return thresholded, "adaptive thresholding"

    _, thresholded = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresholded, "Otsu binarization"


def deskew_image(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """Detect and correct small text rotation.

    The function estimates the angle of foreground text pixels and rotates the
    page back toward horizontal alignment. Deskewing helps Tesseract segment
    words and lines more reliably.
    """
    if len(image.shape) != 2:
        image = convert_to_grayscale(image)

    inverted = cv2.bitwise_not(image)
    coords = np.column_stack(np.where(inverted > 0))
    if coords.size == 0:
        return image, 0.0

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5 or abs(angle) > 20:
        return image, 0.0

    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    deskewed = cv2.warpAffine(
        image,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return deskewed, float(angle)


def preprocess_for_ocr(
    image: np.ndarray,
    mode: str = "enhanced",
) -> Tuple[np.ndarray, List[str]]:
    """Run OCR preprocessing in raw or enhanced mode."""
    if mode == "raw":
        return image, []
    if mode != "enhanced":
        raise ValueError("mode must be either 'raw' or 'enhanced'")

    steps: List[str] = []

    processed = convert_to_grayscale(image)
    steps.append("grayscale conversion")

    processed = reduce_noise(processed)
    steps.append("noise reduction")

    processed = enhance_contrast(processed)
    steps.append("CLAHE contrast enhancement")

    processed, threshold_name = threshold_image(processed)
    steps.append(threshold_name)

    processed, angle = deskew_image(processed)
    if angle:
        steps.append(f"deskew rotation correction ({angle:.2f} degrees)")
    else:
        steps.append("deskew check (no correction needed)")

    return processed, steps


def image_quality_score(image: np.ndarray) -> Dict[str, object]:
    """Return a basic OCR-readiness score from blur and contrast metrics."""
    grayscale = convert_to_grayscale(image)
    blur_score = float(cv2.Laplacian(grayscale, cv2.CV_64F).var())
    contrast = _image_contrast(grayscale)

    score = min(100.0, (blur_score / 5.0) + (contrast * 1.2))
    warnings = []
    if blur_score < 80:
        warnings.append("Image appears blurry")
    if contrast < 35:
        warnings.append("Image contrast is low")

    return {
        "score": round(score, 1),
        "blur_score": round(blur_score, 1),
        "contrast": round(contrast, 1),
        "warnings": warnings,
    }


def encode_image_to_data_url(image: np.ndarray) -> str:
    """Encode an OpenCV image as a PNG data URL for frontend preview."""
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode preprocessed image")
    encoded = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{encoded}"
