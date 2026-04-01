"""
Paper Review System - FastAPI Backend (Groq Edition)
Endpoints: /api/review, /api/health
Serves frontend from ../frontend/
"""

import hashlib
import logging
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from services.pdf_service import (
    extract_sections,
    extract_text_from_pdf,
    get_paper_metadata,
    validate_pdf,
)
from services.rag_service import RAGService
from services.review_service import ReviewService

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("paper_review_system")

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()

MAX_PDF_SIZE_MB    = int(os.getenv("MAX_PDF_SIZE_MB", "20"))
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024
DEFAULT_MODEL      = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Paper Review System",
    description="AI-powered pre-submission research paper review using RAG + Groq LLaMA",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ── Singleton services ────────────────────────────────────────────────────────
rag_service = RAGService()
_review_service: ReviewService | None = None


def get_review_service() -> ReviewService:
    global _review_service
    if _review_service is None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail=(
                    "GROQ_API_KEY is not set. "
                    "Create a .env file with GROQ_API_KEY=your_key_here. "
                    "Get a free key at https://console.groq.com"
                ),
            )
        _review_service = ReviewService(api_key=api_key, model=DEFAULT_MODEL)
    return _review_service


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health_check():
    """Health check endpoint."""
    api_key_set = bool(os.getenv("GROQ_API_KEY", "").strip())
    return {
        "status": "ok",
        "api_key_configured": api_key_set,
        "model": DEFAULT_MODEL,
        "max_pdf_size_mb": MAX_PDF_SIZE_MB,
        "provider": "Groq (Free Tier)",
    }


@app.post("/api/review")
async def review_paper(file: UploadFile = File(...)):
    """
    Main endpoint: upload a PDF, receive a structured review.

    Workflow:
    1. Validate PDF (type, size, readability)
    2. Extract text with PyMuPDF
    3. Detect sections using regex patterns
    4. Chunk & embed with TF-IDF RAG
    5. Retrieve relevant context
    6. Generate review with Groq LLaMA-3.3-70b
    7. Return structured JSON
    """

    # ── Step 1: Validate file type ────────────────────────────────────────────
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Only PDF files are supported. Received: '{filename}'",
        )

    # ── Step 2: Read and validate bytes ──────────────────────────────────────
    try:
        pdf_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

    if len(pdf_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if len(pdf_bytes) > MAX_PDF_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {MAX_PDF_SIZE_MB}MB. "
                   f"Received: {len(pdf_bytes) / 1024 / 1024:.1f}MB",
        )

    # ── Step 3: Validate PDF structure ───────────────────────────────────────
    validation = validate_pdf(pdf_bytes)
    if not validation["valid"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or corrupted PDF: {validation.get('error', 'Unknown error')}",
        )

    paper_id = hashlib.md5(pdf_bytes).hexdigest()
    logger.info(
        f"Processing paper {paper_id} ({filename}, {len(pdf_bytes)//1024}KB, "
        f"{validation['page_count']} pages)"
    )

    # ── Step 4: Extract text ──────────────────────────────────────────────────
    try:
        text = extract_text_from_pdf(pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    if not text or len(text.strip()) < 100:
        raise HTTPException(
            status_code=422,
            detail=(
                "Could not extract sufficient text from this PDF. "
                "The document may be scanned (image-only) or protected. "
                "Please use a text-based PDF."
            ),
        )

    logger.info(f"Extracted {len(text)} characters from {paper_id}")

    # ── Step 5: Parse sections ────────────────────────────────────────────────
    sections = extract_sections(text)
    metadata = get_paper_metadata(text)

    logger.info(
        f"Paper metadata: title='{metadata['title'][:60]}', "
        f"words={metadata['word_count']}, refs={metadata['reference_count']}"
    )

    found_sections = [k for k, v in sections.items() if v and k not in ("full_text", "other")]
    logger.info(f"Detected sections: {found_sections}")

    # ── Step 6: RAG — store and retrieve ─────────────────────────────────────
    if not rag_service.paper_exists(paper_id):
        num_chunks = rag_service.store_paper(paper_id, sections)
        logger.info(f"Stored {num_chunks} chunks for paper {paper_id}")

    retrieval_queries = [
        "research methodology experimental design approach",
        "results performance evaluation metrics comparison",
        "contribution novelty innovation proposed system",
        "limitations future work challenges",
        "related work prior art existing methods",
    ]

    relevant_chunks = []
    seen_texts: set = set()
    for query in retrieval_queries:
        chunks = rag_service.retrieve_relevant(query, paper_id, n_results=3)
        for chunk in chunks:
            preview = chunk["text"][:100]
            if preview not in seen_texts:
                seen_texts.add(preview)
                relevant_chunks.append(chunk)

    logger.info(f"Retrieved {len(relevant_chunks)} relevant chunks")

    # ── Step 7: Generate review ───────────────────────────────────────────────
    try:
        review_service = get_review_service()
    except HTTPException:
        raise

    logger.info(f"Generating review for paper {paper_id} via Groq...")
    review = review_service.generate_review(
        sections=sections,
        metadata=metadata,
        relevant_chunks=relevant_chunks,
    )
    logger.info(
        f"Review generated for {paper_id}: score={review.get('overall_score')}, "
        f"recommendation={review.get('recommendation')}"
    )

    # ── Step 8: Build response ────────────────────────────────────────────────
    return JSONResponse(
        content={
            "success": not review.get("error", False),
            "paper_id": paper_id,
            "paper_metadata": metadata,
            "pdf_info": {
                "filename": filename,
                "page_count": validation["page_count"],
                "file_size_kb": round(len(pdf_bytes) / 1024, 1),
                "sections_detected": found_sections,
            },
            "review": review,
        }
    )


# ── Static files (frontend) ───────────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @app.get("/{path:path}")
    def serve_frontend_fallback(path: str):
        file_path = FRONTEND_DIR / path
        if file_path.exists() and file_path.is_file():
            return FileResponse(str(file_path))
        return FileResponse(str(FRONTEND_DIR / "index.html"))


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    logger.info(f"Starting Paper Review System (Groq) on http://localhost:{port}")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=os.getenv("DEBUG", "false").lower() == "true",
    )
