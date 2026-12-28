from pathlib import Path


def load_library(*args, **kwargs):
    """Load documents and basic text chunks from the AP and TS folders."""
    base_dir = Path(__file__).resolve().parent.parent
    docs = []
    chunks = []

    for folder in ("AP", "TS"):
        folder_path = base_dir / folder
        if not folder_path.exists():
            continue
        for path in sorted(folder_path.rglob("*")):
            if not path.is_file():
                continue
            doc = {"source": str(path.relative_to(base_dir)), "name": path.name}
            docs.append(doc)
            if path.suffix.lower() in {".txt", ".md", ".csv"}:
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    for i in range(0, len(text), 800):
                        piece = text[i:i + 800].strip()
                        if piece:
                            chunks.append({"text": piece, "source": doc["source"]})
                except Exception:
                    pass

    return docs, chunks
