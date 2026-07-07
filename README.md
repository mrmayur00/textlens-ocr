# TextLens OCR

TextLens OCR is a full-stack image-to-text recognition demo built with FastAPI,
OpenCV, Tesseract OCR, and a simple HTML/CSS/JS frontend.

## Features

- `POST /api/ocr` for single image OCR
- `POST /api/ocr/batch` for up to 10 images
- `GET /api/health` health check
- Raw OCR and enhanced OCR comparison
- OpenCV preprocessing: grayscale, denoising, CLAHE contrast enhancement,
  adaptive/Otsu thresholding, and deskew correction
- Confidence comparison, processing time, copy text, and `.txt` download
- Language selector for `eng`, `hin`, and `eng+hin`

## Project Structure

```text
backend/
  app.py
  ocr_engine.py
  preprocessing.py
  utils.py
frontend/
  index.html
  app.js
sample_images/
  README.md
requirements.txt
```

## Install Python Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Install Tesseract Binary

`pytesseract` is only a Python wrapper. You must install the Tesseract OCR
system binary separately.

### Windows

Install the UB Mannheim build:

<https://github.com/UB-Mannheim/tesseract/wiki>

Add the install folder, commonly `C:\Program Files\Tesseract-OCR`, to your
`PATH`. Restart your terminal after updating `PATH`.

### macOS

```bash
brew install tesseract
brew install tesseract-lang
```

### Linux

Ubuntu/Debian:

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin
```

Fedora:

```bash
sudo dnf install tesseract tesseract-langpack-eng tesseract-langpack-hin
```

## Run the Backend

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/api/health
```

## Run the Frontend

Open `frontend/index.html` in a browser, or serve it locally:

```bash
python -m http.server 5173 -d frontend
```

Then open:

<http://localhost:5173>

## API Response

```json
{
  "raw_text": "example",
  "raw_confidence": 72.4,
  "enhanced_text": "example",
  "enhanced_confidence": 91.2,
  "processing_time_ms": 842.51,
  "preprocessing_steps_applied": ["grayscale conversion"]
}
```

The implementation also returns `preprocessed_image`, `quality`, and `filename`
so the frontend can show the before/after preview and image quality warning.
