"""Render the Markdown knowledge base into PDFs under docs/.

The RAG pipeline ingests the PDFs (not the Markdown), so the project exercises
a real PDF -> text -> chunks -> index path. The generated PDFs are committed,
so you only need this script (and PyMuPDF) if you edit knowledge_base/*.md.

    python scripts/build_pdfs.py
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover
    sys.exit("PyMuPDF is required to build PDFs: pip install pymupdf")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "knowledge_base"
OUT = ROOT / "docs"

PAGE_W, PAGE_H = 612, 792  # US Letter
MARGIN = 54
LINE_H = 14
WRAP = 95


def render(md_path: Path, pdf_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    y = MARGIN

    def write(text: str, size: float = 10, font: str = "helv") -> None:
        nonlocal page, y
        if y > PAGE_H - MARGIN:
            page = doc.new_page(width=PAGE_W, height=PAGE_H)
            y = MARGIN
        page.insert_text((MARGIN, y), text, fontsize=size, fontname=font)
        y += LINE_H if size <= 10 else LINE_H + 6

    for raw in md_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            y += 4
            continue
        if line.startswith("# "):
            write(line[2:], size=16, font="hebo")
        elif line.startswith("## "):
            # "Section:" marks a chunk boundary for rag/ingest.py
            write("Section: " + line[3:], size=12, font="hebo")
        else:
            for part in textwrap.wrap(line, WRAP):
                write(part)

    doc.set_metadata({"title": md_path.stem.replace("_", " ").title()})
    doc.save(pdf_path)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for md in sorted(SRC.glob("*.md")):
        pdf = OUT / f"{md.stem}.pdf"
        render(md, pdf)
        print(f"built {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
