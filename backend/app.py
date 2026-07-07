"""FastAPI routes for TextLens OCR."""

from __future__ import annotations

import time
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .ocr_engine import assert_tesseract_available, run_ocr
from .preprocessing import encode_image_to_data_url, image_quality_score, preprocess_for_ocr
from .utils import decode_upload_to_image, require_detected_text, validate_language


app = FastAPI(
    title="TextLens OCR API",
    description=(
        "Image-to-text recognition API using OpenCV preprocessing "
        "and Tesseract OCR."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict:
    """Return service health and Tesseract availability."""
    try:
        assert_tesseract_available()
        return {"status": "ok", "tesseract": "available"}
    except RuntimeError as exc:
        return {"status": "degraded", "tesseract": "missing", "message": str(exc)}


@app.post("/api/ocr")
async def ocr_image(
    file: UploadFile = File(...),
    language: str = Form("eng"),
) -> dict:
    """Run raw and enhanced OCR for one uploaded image."""
    started_at = time.perf_counter()
    language = validate_language(language)

    try:
        assert_tesseract_available()
        image = await decode_upload_to_image(file)
        enhanced_image, steps = preprocess_for_ocr(image, mode="enhanced")

        raw_result = run_ocr(image, language=language)
        enhanced_result = run_ocr(enhanced_image, language=language)
        require_detected_text([raw_result, enhanced_result])

        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        return {
            "filename": file.filename,
            "raw_text": raw_result["text"],
            "raw_confidence": raw_result["confidence"],
            "enhanced_text": enhanced_result["text"],
            "enhanced_confidence": enhanced_result["confidence"],
            "processing_time_ms": elapsed_ms,
            "preprocessing_steps_applied": steps,
            "preprocessed_image": encode_image_to_data_url(enhanced_image),
            "quality": image_quality_score(image),
        }
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {exc}") from exc


@app.post("/api/ocr/batch")
async def ocr_batch(
    files: List[UploadFile] = File(...),
    language: str = Form("eng"),
) -> JSONResponse:
    """Run OCR for multiple images and return per-file results."""
    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="Batch upload is limited to 10 images.",
        )

    results = []
    for upload in files:
        try:
            result = await ocr_image(file=upload, language=language)
            results.append({"ok": True, "result": result})
        except HTTPException as exc:
            results.append(
                {
                    "ok": False,
                    "filename": upload.filename,
                    "status_code": exc.status_code,
                    "error": exc.detail,
                }
            )

    return JSONResponse({"results": results})
