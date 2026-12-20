"""Document loading and fixed-size character chunking with overlap."""
from pathlib import Path
from .config import DOCS_DIR


def load_docs(docs_dir: Path = DOCS_DIR):
    docs = []
    for p in sorted(Path(docs_dir).glob("*.txt")):
        docs.append({"doc_id": p.stem, "text": " ".join(p.read_text(encoding="utf-8").split())})
    if not docs:
        raise FileNotFoundError(f"No .txt documents found in {docs_dir}")
    return docs


def chunk_text(text: str, size: int, overlap: int):
    """Split text into ~size-character chunks, cutting on word boundaries."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    text = " ".join(text.split())
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            sp = text.rfind(" ", start, end)
            if sp > start + size // 2:
                end = sp
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        if start < len(text) and text[start - 1] != " ":  # don't start mid-word
            sp = text.find(" ", start)
            start = sp + 1 if sp != -1 else end
    return chunks


def build_chunks(docs, size: int, overlap: int):
    out = []
    for d in docs:
        for i, c in enumerate(chunk_text(d["text"], size, overlap)):
            out.append({"doc_id": d["doc_id"], "chunk_id": f"{d['doc_id']}#{i}", "text": c})
    return out
