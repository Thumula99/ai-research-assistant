from pathlib import Path
import re
import requests
import fitz  # PyMuPDF

PAPER_DIR = Path("data/papers")
PAPER_DIR.mkdir(parents=True, exist_ok=True)


def _safe_filename(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_-]+", "_", text)
    return text[:80].strip("_")


def download_pdf(pdf_url: str, title: str) -> Path | None:
    """Download a paper PDF into data/papers/."""
    if not pdf_url:
        return None

    filename = _safe_filename(title) + ".pdf"
    path = PAPER_DIR / filename

    if path.exists():
        return path

    response = requests.get(
        pdf_url,
        timeout=60,
        headers={"User-Agent": "student-langgraph-rag-research-assistant/0.2"},
    )
    response.raise_for_status()

    path.write_bytes(response.content)
    return path


def extract_pdf_pages(pdf_path: Path, max_pages: int = 8) -> list[dict]:
    """Return text page by page for citation-friendly chunking."""
    if pdf_path is None or not pdf_path.exists():
        return []

    doc = fitz.open(pdf_path)
    pages = []

    for page_index in range(min(max_pages, len(doc))):
        text = doc[page_index].get_text()
        text = " ".join(text.split())
        if text:
            pages.append({"page": page_index + 1, "text": text})

    return pages


def extract_pdf_text(pdf_path: Path, max_pages: int = 4) -> str:
    """Compatibility helper used by summarization."""
    pages = extract_pdf_pages(pdf_path, max_pages=max_pages)
    return " ".join(page["text"] for page in pages)
