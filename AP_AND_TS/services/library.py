@'
from pathlib import Path

def load_library(*args, **kwargs):
    """Minimal fallback loader for AP and TS document folders."""
    base_dir = Path(__file__).resolve().parent.parent
    docs = []
    for folder in ("AP", "TS"):
        folder_path = base_dir / folder
        if folder_path.exists():
            docs.extend(sorted(str(p) for p in folder_path.rglob("*") if p.is_file()))
    return docs
'@ | Set-Content -Path "E:\RAG_Project\AP_AND_TS\services\library.py"