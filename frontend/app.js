const API_BASE_URL = "http://localhost:8000";

const form = document.querySelector("#uploadForm");
const input = document.querySelector("#imageInput");
const dropZone = document.querySelector("#dropZone");
const previewGrid = document.querySelector("#previewGrid");
const submitButton = document.querySelector("#submitButton");
const results = document.querySelector("#results");
const statusBox = document.querySelector("#status");
const language = document.querySelector("#language");
const qualityPanel = document.querySelector("#qualityPanel");
const template = document.querySelector("#resultTemplate");

let selectedFiles = [];

function setStatus(message, kind = "info") {
  statusBox.className = "rounded-md border p-4 text-sm shadow-sm";
  const styles = {
    info: "border-zinc-200 bg-white text-zinc-700",
    error: "border-red-200 bg-red-50 text-red-800",
    success: "border-teal-200 bg-teal-50 text-teal-900",
  };
  statusBox.classList.add(...styles[kind].split(" "));
  statusBox.textContent = message;
  statusBox.classList.remove("hidden");
}

function updateFiles(files) {
  selectedFiles = Array.from(files);
  previewGrid.innerHTML = "";
  qualityPanel.classList.add("hidden");

  selectedFiles.forEach((file) => {
    const url = URL.createObjectURL(file);
    const img = document.createElement("img");
    img.src = url;
    img.alt = file.name;
    img.className = "h-32 w-full rounded-md border border-zinc-200 object-cover";
    previewGrid.appendChild(img);
  });
}

function confidenceWidth(value) {
  return `${Math.max(0, Math.min(100, Number(value) || 0))}%`;
}

function showQuality(result) {
  const quality = result.quality;
  if (!quality || !quality.warnings || quality.warnings.length === 0) {
    qualityPanel.classList.add("hidden");
    return;
  }

  qualityPanel.innerHTML =
    `<strong>Image quality ${quality.score}/100:</strong> ${quality.warnings.join(", ")}.`;
  qualityPanel.classList.remove("hidden");
}

function downloadText(filename, text) {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${filename.replace(/\.[^/.]+$/, "") || "textlens-ocr"}.txt`;
  link.click();
  URL.revokeObjectURL(url);
}

function renderResult(result, originalUrl) {
  const node = template.content.cloneNode(true);
  const article = node.querySelector("article");
  const bestText = result.enhanced_text || result.raw_text || "";

  node.querySelector(".filename").textContent = result.filename || "Uploaded image";
  node.querySelector(".processing").textContent = `${result.processing_time_ms} ms`;
  node.querySelector(".original").src = originalUrl;
  node.querySelector(".processed").src = result.preprocessed_image;
  node.querySelector(".rawText").value = result.raw_text || "No raw text detected.";
  node.querySelector(".enhancedText").value = result.enhanced_text || "No enhanced text detected.";
  node.querySelector(".confidenceText").textContent =
    `Raw ${result.raw_confidence}% / Enhanced ${result.enhanced_confidence}%`;
  node.querySelector(".rawBar").style.width = confidenceWidth(result.raw_confidence);
  node.querySelector(".enhancedBar").style.width = confidenceWidth(result.enhanced_confidence);
  node.querySelector(".steps").textContent =
    `Steps: ${result.preprocessing_steps_applied.join(" -> ")}`;

  node.querySelector(".copyButton").addEventListener("click", async () => {
    await navigator.clipboard.writeText(bestText);
    setStatus("Extracted text copied.", "success");
  });

  node.querySelector(".downloadButton").addEventListener("click", () => {
    downloadText(result.filename || "textlens-ocr", bestText);
  });

  results.prepend(article);
  showQuality(result);
}

async function sendFiles(files) {
  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));
  formData.append("language", language.value);

  const endpoint = files.length > 1 ? "/api/ocr/batch" : "/api/ocr";
  if (files.length === 1) {
    formData.delete("files");
    formData.append("file", files[0]);
  }

  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    method: "POST",
    body: formData,
  });

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.detail || "OCR request failed.");
  }
  return payload;
}

input.addEventListener("change", (event) => updateFiles(event.target.files));

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("border-teal-500", "bg-teal-50");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("border-teal-500", "bg-teal-50");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("border-teal-500", "bg-teal-50");
  input.files = event.dataTransfer.files;
  updateFiles(event.dataTransfer.files);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (selectedFiles.length === 0) {
    setStatus("Choose at least one image first.", "error");
    return;
  }

  submitButton.disabled = true;
  submitButton.textContent = "Processing...";
  setStatus("Running OCR. Larger or low-quality images can take a few seconds.");

  try {
    const originalUrls = new Map(
      selectedFiles.map((file) => [file.name, URL.createObjectURL(file)]),
    );
    const payload = await sendFiles(selectedFiles);

    if (selectedFiles.length === 1) {
      renderResult(payload, originalUrls.get(selectedFiles[0].name));
    } else {
      payload.results.forEach((item) => {
        if (item.ok) {
          renderResult(item.result, originalUrls.get(item.result.filename));
        } else {
          setStatus(`${item.filename}: ${item.error}`, "error");
        }
      });
    }
    setStatus("OCR complete.", "success");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Run OCR";
  }
});
