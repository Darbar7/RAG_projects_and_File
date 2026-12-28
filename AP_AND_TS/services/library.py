from pathlib import Path


def load_library(*args, **kwargs):
    """Load file paths from the AP and TS folders."""
    base_dir = Path(__file__).resolve().parent.parent
    docs = []
    for folder in ("AP", "TS"):
        folder_path = base_dir / folder
        if folder_path.exists():
            docs.extend(sorted(str(p) for p in folder_path.rglob("*") if p.is_file()))
    return docs