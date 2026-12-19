"""PDF -> text -> section chunks -> BM25 index (rag/index.json).

    python rag/ingest.py docs

Retrieval is lexical (BM25) on purpose: it is deterministic, needs no
embedding API, and makes retrieval-recall tests reproducible in CI. Swapping
in a vector store only means replacing bankbot/retriever.py.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pypdf import PdfReader  # noqa: E402

from bankbot.config import DOCS_DIR, INDEX_PATH  # noqa: E402
from bankbot.text import split_sentences, tokenize  # noqa: E402

SECTION_PREFIX = "Section:"


def pdf_lines(path: Path) -> list[str]:
    reader = PdfReader(str(path))
    lines: list[str] = []
    for page in reader.pages:
        lines.extend(l.strip() for l in (page.extract_text() or "").splitlines() if l.strip())
    return lines


def chunk_document(path: Path) -> list[dict]:
    """One chunk per section. Wrapped lines are re-joined into sentences."""
    lines = pdf_lines(path)
    title = lines[0] if lines else path.stem
    chunks: list[dict] = []
    section, buf = "Overview", []

    def flush() -> None:
        text = " ".join(buf).strip()
        if text:
            chunks.append(
                {
                    "id": f"{path.stem}#{len(chunks) + 1}",
                    "source": path.name,
                    "title": title,
                    "section": section,
                    "text": text,
                    "sentences": split_sentences(text),
                }
            )

    for line in lines[1:]:
        if line.startswith(SECTION_PREFIX):
            flush()
            section, buf = line[len(SECTION_PREFIX):].strip(), []
        else:
            buf.append(line)
    flush()
    return chunks


def build_index(docs_dir: Path) -> dict:
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {docs_dir}")
    chunks = [c for pdf in pdfs for c in chunk_document(pdf)]

    df: Counter[str] = Counter()
    for c in chunks:
        # section heading is indexed with the body so "card limits" finds the section
        c["tokens"] = tokenize(f"{c['section']} {c['text']}")
        df.update(set(c["tokens"]))
    n = len(chunks)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    avg_len = sum(len(c["tokens"]) for c in chunks) / n
    return {"documents": [p.name for p in pdfs], "avg_len": avg_len, "idf": idf, "chunks": chunks}


def main() -> None:
    docs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS_DIR
    index = build_index(docs_dir)
    INDEX_PATH.write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"Indexed {len(index['chunks'])} chunks from {len(index['documents'])} PDFs -> {INDEX_PATH}")


if __name__ == "__main__":
    main()
