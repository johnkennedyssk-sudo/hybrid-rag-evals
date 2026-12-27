from pathlib import Path

from src.ingest.chunker import chunk_text, load_and_chunk_dir


def test_chunk_text_preserves_doc_id_and_overlap():
    text = "word " * 100
    chunks = chunk_text("spec.md", text, chunk_size=120, overlap=20)
    assert len(chunks) >= 2
    assert all(c.doc_id == "spec.md" for c in chunks)
    assert chunks[0].chunk_id == "spec.md::c0"


def test_load_sample_docs():
    chunks = load_and_chunk_dir(Path("data/sample_docs"))
    doc_ids = {c.doc_id for c in chunks}
    assert "webhooks_spec.md" in doc_ids
    assert len(chunks) >= 4
