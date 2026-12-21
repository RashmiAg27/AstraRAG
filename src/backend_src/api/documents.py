import logging
import re
from pathlib import Path

import requests
from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile
from pydantic import BaseModel

from src.backend_src.security.upload_scanner import scan_upload, is_url_safe_to_fetch
from src.rag_doc_ingestion.config.doc_ingestion_settings import DocIngestionSettings
from src.rag_doc_ingestion.ingest_docs import build_vector_store_from_documents, is_ingesting, set_ingesting

logger = logging.getLogger(__name__)
router = APIRouter()
settings = DocIngestionSettings()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm"}


class UrlIngestRequest(BaseModel):
    url: str


@router.post("/documents/upload")
async def upload_document(file: UploadFile, background_tasks: BackgroundTasks):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    contents = await file.read()
    rejection = scan_upload(file.filename, contents)
    if rejection:
        raise HTTPException(400, f"Upload rejected: {rejection}")

    dest_dir = Path(settings.DOCUMENTS_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / Path(file.filename).name  # .name strips any directory components
    dest_path.write_bytes(contents)
    logger.info(f"Saved upload to {dest_path}")

    set_ingesting(True)
    background_tasks.add_task(build_vector_store_from_documents)
    return {"file_name": dest_path.name, "status": "ingestion_started"}


@router.post("/documents/ingest-url")
def ingest_url(payload: UrlIngestRequest, background_tasks: BackgroundTasks):
    safe, reason = is_url_safe_to_fetch(payload.url)
    if not safe:
        raise HTTPException(400, f"URL rejected: {reason}")

    try:
        response = requests.get(payload.url, timeout=10)
        response.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(400, f"Could not fetch URL: {e}")

    dest_dir = Path(settings.DOCUMENTS_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", payload.url).strip("_")[:100] + ".html"
    dest_path = dest_dir / safe_name
    dest_path.write_text(response.text, encoding="utf-8")
    logger.info(f"Saved fetched URL content to {dest_path}")

    set_ingesting(True)
    background_tasks.add_task(build_vector_store_from_documents)
    return {"url": payload.url, "file_name": safe_name, "status": "ingestion_started"}


@router.get("/documents/status")
def ingestion_status():
    return {"ingesting": is_ingesting()}
