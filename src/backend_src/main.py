import logging
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from src.backend_src.api.chat import router as chat_router
from src.backend_src.api.documents import router as documents_router
from src.backend_src.config.backend_settings import Settings
from src.rag_doc_ingestion.ingest_docs import clear_knowledge_base

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

app = FastAPI()
app.include_router(chat_router)
app.include_router(documents_router)

settings = Settings()
app.mount("/files", StaticFiles(directory=settings.DOCUMENTS_DIR), name="files")


@app.on_event("startup")
def flush_on_startup():
    clear_knowledge_base()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.backend_src.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
    )