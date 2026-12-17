from __future__ import annotations

from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient

from server import create_app


def _make_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hybrid RAG combines dense FAISS embeddings with BM25 lexical search.", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_chatpdf_index_and_health() -> None:
    client = TestClient(create_app())
    r = client.get("/")
    assert r.status_code == 200
    assert "DocuMind AI — Obsidian Instrument RAG Studio" in r.text

    with patch("server.ollama_models", return_value=["llama3.2:1b", "nomic-embed-text:latest"]):
        h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["ollama_connected"] is True
    assert "llama3.2:1b" in h.json()["models"]
    assert "doc_manifest" in h.json()
    assert "saved_index_details" in h.json()


def test_chatpdf_upload_search_stream_and_transcript() -> None:
    client = TestClient(create_app())

    up = client.post(
        "/api/upload",
        files={"files": ("hybrid.pdf", _make_pdf(), "application/pdf")},
        data={"use_ocr": "false", "reset_existing": "true"},
    )
    assert up.status_code == 200
    assert up.json()["total_chunks"] >= 1
    assert "hybrid.pdf" in up.json()["active_docs"]

    pdf_res = client.get("/api/pdf/hybrid.pdf")
    assert pdf_res.status_code == 200

    with patch("server.stream_answer", return_value=iter(["Hybrid RAG fuses ", "FAISS and BM25 [1]."])):
        chat_res = client.post(
            "/api/chat/stream",
            json={"prompt": "What does Hybrid RAG combine?", "provider": "Ollama (Local)", "model": "llama3.2:1b", "min_score": 0.0},
        )
    assert chat_res.status_code == 200
    assert "FAISS and BM25" in chat_res.text

    md = client.post("/api/transcript", json={"messages": [{"role": "user", "content": "Hi"}], "fmt": "md"})
    assert md.status_code == 200
    assert "# DocuMind AI Grounded Transcript" in md.text

