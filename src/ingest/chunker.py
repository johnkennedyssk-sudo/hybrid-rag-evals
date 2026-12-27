from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str


def chunk_text(doc_id: str, text: str, chunk_size: int = 240, overlap: int = 40) -> list[Chunk]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    idx = 0
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if not piece:
            continue
        chunks.append(Chunk(doc_id=doc_id, chunk_id=f"{doc_id}::c{idx}", text=piece))
        idx += 1
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def load_and_chunk_dir(docs_dir: Path, chunk_size: int = 240, overlap: int = 40) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        all_chunks.extend(chunk_text(path.name, path.read_text(encoding="utf-8"), chunk_size, overlap))
    return all_chunks
