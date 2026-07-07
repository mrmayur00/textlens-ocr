"""Shared helpers for validation, decoding, and API responses."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
SUPPORTED_LANGUAGES = {"eng", "hin", "eng+hin"}


def validate_language(language: str) -> str:
    """Validate the requested Tesseract language pack."""
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported language '{language}'. Use one of: "
                f"{', '.join(sorted(SUPPORTED_LANGUAGES))}."
            ),
        )
    return language


def validate_upload(file: UploadFile) -> None:
    """Validate extension and content type for uploaded images."""
    filename = file.filename or ""
    extension = f".{filename.rsplit('.', 1)[-1].lower()}" if "." in filename else ""

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Upload a jpg, jpeg, png, or webp image.",
        )

    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Invalid content type. Upload a jpg, jpeg, png, or webp image.",
        )


async def decode_upload_to_image(file: UploadFile) -> np.ndarray:
    """Read an upload into an OpenCV image array."""
    validate_upload(file)
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    array = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not read image. The file may be corrupted or unsupported.",
        )
    return image


def require_detected_text(results: Iterable[dict]) -> None:
    """Reject requests where no OCR mode finds readable text."""
    if not any(str(result.get("text", "")).strip() for result in results):
        raise HTTPException(
            status_code=422,
            detail=(
                "No text detected. Try a sharper image with better lighting "
                "and contrast."
            ),
        )
