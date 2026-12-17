"""FastAPI backend for DocuMind AI (Obsidian Instrument RAG Studio)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from providers import (
    ALL_PROVIDERS,
    NOT_FOUND,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    PROVIDER_OLLAMA,
    build_context,
    ollama_models,
    resolve_api_key,
    sources_footer,
    stream_answer,
)
from rag import (
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    RAGStore,
    build_indexes,
    chunk_blocks,
    delete_store,
    ensure_compatible,
    extract_pdf,
    list_saved_indexes,
    load_embedding_model,
    load_store,
    save_store,
    search,
)

PROJECT_DIR = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_DIR / "static"
UPLOAD_DIR = DATA_DIR / "uploads"


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    provider: str = PROVIDER_OLLAMA
    model: str = OLLAMA_MODEL
    api_key: str = ""
    top_k: int = Field(default=6, ge=1, le=15)
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)
    hybrid: bool = True
    doc_filter: list[str] = Field(default_factory=list)


class SaveIndexRequest(BaseModel):
    name: str = Field(..., min_length=1)


class TranscriptRequest(BaseModel):
    messages: list[dict[str, str]]
    fmt: str = "md"


def create_app() -> FastAPI:
    app = FastAPI(title="DocuMind AI — Obsidian Instrument RAG Studio", version="4.0.0")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    state: dict[str, Any] = {
        "store": RAGStore(embedding_model=EMBEDDING_MODEL_NAME),
        "embed_model": None,
    }

    def get_embed_model():
        if state["embed_model"] is None:
            state["embed_model"] = load_embedding_model()
        return state["embed_model"]

    def _build_manifest(store: RAGStore) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        char_counts: dict[str, int] = {}
        for doc_name, chunk_text in zip(store.doc_names, store.chunks):
            counts[doc_name] = counts.get(doc_name, 0) + 1
            char_counts[doc_name] = char_counts.get(doc_name, 0) + len(chunk_text)
        manifest: list[dict[str, Any]] = []
        for doc_name in sorted(set(store.doc_names)):
            meta = store.pdf_metadata.get(doc_name, {})
            manifest.append({
                "name": doc_name,
                "pages": meta.get("pages", 1),
                "chunks": meta.get("num_chunks", counts.get(doc_name, 0)),
                "tables": meta.get("tables", 0),
                "chars": meta.get("total_text_length", char_counts.get(doc_name, 0)),
                "ocr_pages": len(meta.get("ocr_pages", [])),
                "has_pdf_file": (UPLOAD_DIR / Path(doc_name).name).is_file(),
            })
        return manifest

    def _saved_index_details() -> list[dict[str, Any]]:
        details: list[dict[str, Any]] = []
        for idx_name in list_saved_indexes():
            meta_file = DATA_DIR / idx_name / "meta.json"
            info: dict[str, Any] = {
                "name": idx_name,
                "docs": 0,
                "chunks": 0,
                "embedding_model": EMBEDDING_MODEL_NAME,
            }
            if meta_file.is_file():
                try:
                    raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    info["docs"] = len(set(raw_meta.get("doc_names", [])))
                    info["chunks"] = len(raw_meta.get("chunks", []))
                    info["embedding_model"] = raw_meta.get("embedding_model") or EMBEDDING_MODEL_NAME
                except Exception:
                    pass
            details.append(info)
        return details

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found")
        return FileResponse(str(idx))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        models = ollama_models(OLLAMA_BASE_URL) or []
        chat_models = [m for m in models if "embed" not in m.lower()]
        store: RAGStore = state["store"]
        return {
            "ollama_connected": len(models) > 0,
            "ollama_base_url": OLLAMA_BASE_URL,
            "default_model": chat_models[0] if chat_models else OLLAMA_MODEL,
            "models": chat_models or models,
            "providers": ALL_PROVIDERS,
            "saved_indexes": list_saved_indexes(),
            "saved_index_details": _saved_index_details(),
            "active_docs": sorted(set(store.doc_names)),
            "total_chunks": len(store.chunks),
            "doc_manifest": _build_manifest(store),
            "embedding_model": EMBEDDING_MODEL_NAME,
        }

    @app.post("/api/upload")
    async def upload_pdfs(
        files: list[UploadFile] = File(...),
        use_ocr: bool = Form(True),
        reset_existing: bool = Form(False),
    ) -> dict[str, Any]:
        if reset_existing:
            state["store"] = RAGStore(embedding_model=EMBEDDING_MODEL_NAME)

        store: RAGStore = state["store"]
        uploaded_docs: list[dict[str, Any]] = []
        for f in files:
            raw = await f.read()
            name = Path(f.filename or "document.pdf").name
            if not name.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail=f"{name}: only PDF files are supported.")
            (UPLOAD_DIR / name).write_bytes(raw)
            blocks, meta = extract_pdf(raw)
            if not blocks:
                raise HTTPException(status_code=400, detail=f"No text extracted from {name}.")
            chunk_texts, chunk_meta = chunk_blocks(blocks)
            meta["num_chunks"] = len(chunk_texts)
            meta["total_text_length"] = sum(len(c) for c in chunk_texts)
            store.chunks.extend(chunk_texts)
            store.doc_names.extend([name] * len(chunk_texts))
            store.chunk_meta.extend(chunk_meta)
            store.pdf_metadata[name] = meta
            uploaded_docs.append({"name": name, "pages": meta.get("pages", 1), "chunks": len(chunk_texts)})

        build_indexes(store, get_embed_model())
        return {
            "uploaded": uploaded_docs,
            "active_docs": sorted(set(store.doc_names)),
            "total_chunks": len(store.chunks),
            "doc_manifest": _build_manifest(store),
        }

    @app.get("/api/pdf/{filename}")
    def get_pdf(filename: str) -> FileResponse:
        safe = Path(filename).name
        fp = UPLOAD_DIR / safe
        if not fp.is_file():
            raise HTTPException(status_code=404, detail="PDF file not found")
        return FileResponse(str(fp), media_type="application/pdf", filename=safe)

    @app.get("/api/indexes")
    def list_indexes() -> dict[str, Any]:
        return {"indexes": list_saved_indexes(), "details": _saved_index_details()}

    @app.post("/api/indexes/save")
    def save_active_index(req: SaveIndexRequest) -> dict[str, Any]:
        store: RAGStore = state["store"]
        if not store.chunks:
            raise HTTPException(status_code=400, detail="Upload at least one PDF before saving an index.")
        save_store(store, req.name)
        return {"status": "saved", "indexes": list_saved_indexes(), "details": _saved_index_details()}

    @app.post("/api/indexes/load/{name}")
    def load_saved_index(name: str) -> dict[str, Any]:
        try:
            loaded = load_store(name)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Could not load index '{name}': {exc}") from exc
        ensure_compatible(loaded, get_embed_model())
        state["store"] = loaded
        return {
            "active_docs": sorted(set(loaded.doc_names)),
            "total_chunks": len(loaded.chunks),
            "doc_manifest": _build_manifest(loaded),
        }

    @app.delete("/api/indexes/{name}")
    def remove_saved_index(name: str) -> dict[str, Any]:
        delete_store(name)
        return {"status": "deleted", "indexes": list_saved_indexes(), "details": _saved_index_details()}

    @app.get("/api/docs/{filename}/chunks")
    def get_doc_chunks(filename: str) -> dict[str, Any]:
        store: RAGStore = state["store"]
        safe = Path(filename).name
        items = []
        for idx, (doc_name, text) in enumerate(zip(store.doc_names, store.chunks)):
            if doc_name == safe:
                m = store.chunk_meta[idx] if idx < len(store.chunk_meta) else {}
                items.append({
                    "page": m.get("page", 1),
                    "section": m.get("section", ""),
                    "type": m.get("type", "text"),
                    "text": text,
                })
        return {"doc": safe, "chunks": items}

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        store: RAGStore = state["store"]
        if not store.chunks:
            raise HTTPException(status_code=400, detail="Upload a PDF or load a saved index first.")

        t0 = time.perf_counter()
        results = search(
            store,
            get_embed_model(),
            req.prompt,
            req.top_k,
            hybrid=req.hybrid,
            doc_filter=req.doc_filter or None,
            min_score=req.min_score,
        )
        search_ms = round((time.perf_counter() - t0) * 1000, 1)

        def event_stream() -> Iterator[str]:
            telemetry = {
                "search_ms": search_ms,
                "matched": len(results),
                "floor": req.min_score,
                "hybrid": req.hybrid,
                "top_k": req.top_k,
            }
            yield f"data: {json.dumps({'sources': results, 'telemetry': telemetry})}\n\n"
            if not results:
                yield f"data: {json.dumps({'token': NOT_FOUND, 'done': True})}\n\n"
                return

            context, _ = build_context(results)
            key = resolve_api_key(req.provider, req.api_key)
            full_text = ""
            try:
                for delta in stream_answer(req.provider, req.prompt, context, key, ollama_model=req.model):
                    full_text += delta
                    yield f"data: {json.dumps({'token': delta})}\n\n"
                footer = sources_footer(full_text, results)
                if footer:
                    yield f"data: {json.dumps({'token': footer})}\n\n"
                yield f"data: {json.dumps({'done': True})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/transcript")
    def export_transcript(req: TranscriptRequest) -> Response:
        lines = ["# DocuMind AI Grounded Transcript", ""]
        for m in req.messages:
            lines.append(f"## {m.get('role', 'user').title()}")
            lines.append(m.get("content", ""))
            lines.append("")
        md_text = "\n".join(lines)
        if req.fmt == "pdf":
            pdf = pymupdf.open()
            page = pdf.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 760), md_text[:4000], fontsize=10.5)
            pdf_bytes = pdf.tobytes()
            pdf.close()
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": 'attachment; filename="documind_transcript.pdf"'},
            )
        return PlainTextResponse(
            content=md_text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="documind_transcript.md"'},
        )

    return app


app = create_app()

