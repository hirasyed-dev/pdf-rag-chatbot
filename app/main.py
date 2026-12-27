import hashlib
import os
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config, db, rag, vector_store
from app.ingest import file_hash, ingest_pdf
from app.pdf_utils import PDFValidationError, extract_single_page, validate_upload

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="AI PDF Chatbot", version="3.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    top_k: int = Field(5, ge=1, le=20)
    doc_ids: list[str] | None = None
    page: int | None = Field(None, ge=1)
    history: list[ChatTurn] = Field(default_factory=list)


def _resolve_pdf_path(doc_id: str) -> tuple[dict, str]:
    doc = db.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    uploaded = os.path.join(config.UPLOAD_DIR, f"{doc_id}.pdf")
    if os.path.exists(uploaded):
        return doc, uploaded

    library_candidate = os.path.join(config.LIBRARY_DIR, doc["filename"])
    if os.path.exists(library_candidate):
        return doc, library_candidate

    raise HTTPException(
        status_code=404,
        detail="Source PDF file is no longer available on disk.",
    )


@app.get("/", include_in_schema=False)
def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"message": "AI PDF Chatbot API is running. Visit /docs for API docs."}
    return FileResponse(str(index_path))


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/status")
def system_status():
    docs = db.list_documents()
    backend = rag.active_backend()
    return {
        "status": "healthy",
        "backend": backend,
        "document_count": len(docs),
        "total_pages": sum(d["page_count"] for d in docs),
        "total_chunks": sum(d["chunk_count"] for d in docs),
    }


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    """Upload one PDF from the app: validate, extract, chunk, embed, store."""
    contents = await file.read()

    try:
        validate_upload(file.filename or "", len(contents))
    except PDFValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    doc_id = hashlib.sha256(contents).hexdigest()[:32]
    file_path = os.path.join(config.UPLOAD_DIR, f"{doc_id}.pdf")
    with open(file_path, "wb") as f:
        f.write(contents)

    try:
        return await run_in_threadpool(
            ingest_pdf, file_path, file.filename, doc_id, "upload"
        )
    except PDFValidationError as e:
        os.remove(file_path)  # do not keep unreadable files
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/documents")
def list_documents():
    return {"documents": db.list_documents()}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document together with its vectors."""
    existing = db.get_document(doc_id)
    removed = await run_in_threadpool(vector_store.delete_document, doc_id)
    if existing is None and removed == 0:
        raise HTTPException(status_code=404, detail="Document not found.")

    db.delete_document(doc_id)
    uploaded_copy = os.path.join(config.UPLOAD_DIR, f"{doc_id}.pdf")
    if os.path.exists(uploaded_copy):
        os.remove(uploaded_copy)
    return {"doc_id": doc_id, "deleted": True, "chunks_removed": removed}


@app.post("/index-folder")
async def index_folder():
    """Index every PDF in the company's existing folder (LIBRARY_DIR in .env).
    Files that are already indexed are skipped."""
    os.makedirs(config.LIBRARY_DIR, exist_ok=True)
    results = []
    for name in sorted(os.listdir(config.LIBRARY_DIR)):
        if not name.lower().endswith(".pdf"):
            continue
        path = os.path.join(config.LIBRARY_DIR, name)
        try:
            validate_upload(name, os.path.getsize(path))
            result = await run_in_threadpool(
                ingest_pdf, path, name, file_hash(path), "folder"
            )
        except PDFValidationError as e:
            result = {"filename": name, "status": "skipped", "reason": str(e)}
        results.append(result)
    return {"folder": config.LIBRARY_DIR, "results": results}


@app.get("/search")
async def search_documents(
    q: str = Query(..., min_length=2, description="Your question or search phrase"),
    top_k: int = Query(5, ge=1, le=20),
    doc_id: list[str] | None = Query(None, description="Limit to these documents"),
    page: int | None = Query(None, ge=1, description="Limit to one page number"),
):
    """Semantic search without any LLM: returns the best passages with page citations."""
    started = time.perf_counter()
    results = await run_in_threadpool(vector_store.search, q, top_k, doc_id, page)
    return {
        "query": q,
        "took_ms": round((time.perf_counter() - started) * 1000),
        "results": results,
    }


@app.post("/chat")
async def chat_with_documents(payload: ChatRequest):
    """Answer a question using retrieved PDF passages and return page-level citations."""
    history = [turn.model_dump() for turn in payload.history]
    return await run_in_threadpool(
        rag.answer_question,
        payload.question,
        payload.top_k,
        payload.doc_ids,
        payload.page,
        history,
    )


@app.get("/documents/{doc_id}/file")
def get_document_file(doc_id: str):
    """Stream the original PDF inline for the interactive document viewer."""
    doc, path = _resolve_pdf_path(doc_id)
    return FileResponse(
        path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc["filename"]}"'},
    )


@app.get("/documents/{doc_id}/pages/{page_number}")
async def get_document_page(doc_id: str, page_number: int):
    """Return extracted text for a single page so the UI can highlight citations."""
    doc, path = _resolve_pdf_path(doc_id)
    try:
        text = await run_in_threadpool(extract_single_page, path, page_number)
    except PDFValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "doc_id": doc_id,
        "filename": doc["filename"],
        "page_number": page_number,
        "page_count": doc["page_count"],
        "text": text,
    }
