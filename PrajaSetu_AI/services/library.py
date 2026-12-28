"""Scheme documents that ship with the repository, loaded for every visitor."""
from __future__ import annotations

import io
import logging
from pathlib import Path

import streamlit as st

from services.rag_engine import RAGPipelineAdapter

APP_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = APP_DIR.parent

# (folder, jurisdiction). Add PDF, TXT or MD files to these folders and push.
FOLDERS = [
    (REPO_DIR / "TS_GVT" / "ts_govt_file", "GENERAL"),
    (APP_DIR / "documents" / "AP", "AP"),
    (APP_DIR / "documents" / "TS", "TS"),
    (APP_DIR / "documents" / "CENTRAL", "CENTRAL"),
]
TS_WORDS = ("telangana", "shaadi", "kalyana")


class _File(io.BytesIO):
    def __init__(self, path: Path) -> None:
        super().__init__(path.read_bytes())
        self.name = path.name


@st.cache_resource(show_spinner="Loading scheme documents (first visit only)…")
def load_library() -> tuple[list[dict], list[dict]]:
    docs, chunks, seen = [], [], set()
    for folder, default_state in FOLDERS:
        for path in sorted(folder.rglob("*")) if folder.is_dir() else []:
            if path.suffix.lower() not in {".pdf", ".txt", ".md"} or path.name == "requirements.txt":
                continue
            state = default_state
            if state == "GENERAL" and any(word in path.name.lower() for word in TS_WORDS):
                state = "TS"
            try:
                passages = []
                for text, page in RAGPipelineAdapter.extract(_File(path)):
                    for chunk in RAGPipelineAdapter.split_text(text):
                        if chunk not in seen:
                            seen.add(chunk)
                            passages.append({"text": chunk, "source": path.name, "page": page, "state": state})
            except Exception:
                logging.warning("Could not read %s", path.name, exc_info=True)
                continue
            if passages:
                chunks.extend(passages)
                docs.append({"name": path.name, "state": state, "chunks": len(passages)})
    return docs, chunks
