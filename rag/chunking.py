def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """
    Simple word-based chunking.
    Good enough for a student MVP.
    """
    words = text.split()
    chunks = []

    if not words:
        return chunks

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def build_chunks_from_papers(papers: list[dict]) -> list[dict]:
    """
    Convert paper abstracts / PDF pages into citation-friendly chunks.
    Each chunk has text + metadata.
    """
    all_chunks = []

    for paper_index, paper in enumerate(papers, start=1):
        title = paper.get("title", "Untitled")
        url = paper.get("abs_url", "")
        published = paper.get("published", "")

        # Always include abstract chunks.
        abstract = paper.get("summary", "")
        for chunk_index, chunk in enumerate(chunk_text(abstract, chunk_size=250, overlap=50), start=1):
            all_chunks.append(
                {
                    "id": f"paper{paper_index}_abstract_{chunk_index}",
                    "text": chunk,
                    "metadata": {
                        "paper_index": paper_index,
                        "title": title,
                        "source": "abstract",
                        "page": "abstract",
                        "chunk_index": chunk_index,
                        "url": url,
                        "published": published,
                    },
                }
            )

        # Include optional PDF page chunks if they exist.
        for page in paper.get("pdf_pages", []):
            page_number = page.get("page")
            page_text = page.get("text", "")
            for chunk_index, chunk in enumerate(chunk_text(page_text), start=1):
                all_chunks.append(
                    {
                        "id": f"paper{paper_index}_page{page_number}_{chunk_index}",
                        "text": chunk,
                        "metadata": {
                            "paper_index": paper_index,
                            "title": title,
                            "source": "pdf",
                            "page": page_number,
                            "chunk_index": chunk_index,
                            "url": url,
                            "published": published,
                        },
                    }
                )

    return all_chunks
