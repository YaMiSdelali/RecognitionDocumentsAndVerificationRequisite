# src/api.py
import os
import sys
import time
import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from pydantic import BaseModel, Field
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.chdir(str(ROOT_DIR))

from inference import HybridOCR, MODEL_VERSION, document_to_images

LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
logger = logging.getLogger("ocr_api")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler(LOG_DIR / "api_requests.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    logger.addHandler(fh)


def log_request(filename, status, pages, dt, model):
    logger.info(f"file={filename} | status={status} | pages={pages} | "
                f"time={dt:.3f}s | model={model} | version={MODEL_VERSION}")


# === Pydantic-модели (ключи ТОЧНО как в inference.py) ===
class HealthResponse(BaseModel):
    status: str
    model_version: str
    crnn_onnx: bool
    trocr_lora: bool
    device: str


class RequisitesResponse(BaseModel):
    inn: Optional[str] = None
    kpp: Optional[str] = None
    ogrn: Optional[str] = None
    bik: Optional[str] = None
    number: Optional[str] = None
    inn_customer: Optional[str] = None
    inn_executor: Optional[str] = None
    kpp_customer: Optional[str] = None
    kpp_executor: Optional[str] = None
    ogrn_customer: Optional[str] = None
    ogrn_executor: Optional[str] = None


class PredictResponse(BaseModel):
    status: str
    model_version: str
    model_used: str
    pages: int
    confidence: float
    inference_time_s: float
    requisites: RequisitesResponse
    text_preview: str = Field(..., description="Первые 500 символов текста")


class ErrorResponse(BaseModel):
    status: str
    detail: str


app = FastAPI(title="1С-КСУ OCR", version=MODEL_VERSION)
_engine: Optional[HybridOCR] = None

SUPPORTED = {"image/png", "image/jpeg", "image/jpg", "application/pdf",
             "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
MAX_SIZE = 50 * 1024 * 1024


def get_engine():
    global _engine
    if _engine is None:
        _engine = HybridOCR()
    return _engine


@app.on_event("startup")
async def startup():
    global _engine
    try:
        _engine = HybridOCR()
        logger.info(f"✅ Движок инициализирован, версия {MODEL_VERSION}")
    except Exception as e:
        logger.error(f"❌ Ошибка инициализации: {e}")
        raise


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health():
    return HealthResponse(**get_engine().health())


@app.post("/predict", response_model=PredictResponse,
          responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
          tags=["ocr"])
async def predict(
    file: UploadFile = File(...),
    enable_trocr: bool = Form(True)
):
    t0 = time.perf_counter()
    if file.content_type not in SUPPORTED:
        log_request(file.filename, "rejected_type", 0, 0.0, "none")
        raise HTTPException(400, f"Неподдерживаемый тип: {file.content_type}")

    suffix = Path(file.filename).suffix.lower() if file.filename else ".bin"
    if suffix not in {".png", ".jpg", ".jpeg", ".pdf", ".docx"}:
        suffix = ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        if len(content) == 0:
            os.unlink(tmp.name)
            log_request(file.filename, "empty_file", 0, 0.0, "none")
            raise HTTPException(400, "Файл пустой.")
        if len(content) > MAX_SIZE:
            os.unlink(tmp.name)
            log_request(file.filename, "too_large", 0, 0.0, "none")
            raise HTTPException(400, f"Файл слишком большой ({len(content)} байт).")
        tmp.write(content)
        tmp_path = tmp.name

    try:
        engine = get_engine()
        result = engine.process_document(tmp_path, enable_trocr=enable_trocr)
        dt = time.perf_counter() - t0
        log_request(file.filename, "ok", result["pages"], dt, result["model_used"])
        return PredictResponse(
            status="ok", model_version=MODEL_VERSION,
            model_used=result["model_used"], pages=result["pages"],
            confidence=result["confidence"], inference_time_s=round(dt, 3),
            requisites=RequisitesResponse(**result["requisites"]),
            text_preview=result["text"][:500],
        )
    except ValueError as e:
        log_request(file.filename, "value_error", 0, time.perf_counter() - t0, "none")
        raise HTTPException(400, str(e))
    except Exception as e:
        log_request(file.filename, "internal_error", 0, time.perf_counter() - t0, "none")
        raise HTTPException(500, f"Ошибка инференса: {e}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.get("/", tags=["system"])
async def root():
    return {"service": "1С-КСУ OCR", "version": MODEL_VERSION,
            "docs": "/docs", "health": "/health"}