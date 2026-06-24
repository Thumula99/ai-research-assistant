import xml.etree.ElementTree as ET
from urllib.parse import urlencode
import requests

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = "{http://www.w3.org/2005/Atom}"


def _clean_text(text: str) -> str:
    return " ".join((text or "").split())


def search_arxiv(query: str, max_results: int = 3) -> list[dict]:
    """Search arXiv using the public Atom API."""
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    url = f"{ARXIV_API_URL}?{urlencode(params)}"

    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "student-langgraph-rag-research-assistant/0.2"},
    )
    response.raise_for_status()

    root = ET.fromstring(response.text)
    entries = root.findall(f"{ATOM_NS}entry")

    papers = []

    for entry in entries:
        title = _clean_text(entry.findtext(f"{ATOM_NS}title"))
        summary = _clean_text(entry.findtext(f"{ATOM_NS}summary"))
        published = _clean_text(entry.findtext(f"{ATOM_NS}published"))[:10]
        abs_url = _clean_text(entry.findtext(f"{ATOM_NS}id"))

        authors = []
        for author in entry.findall(f"{ATOM_NS}author"):
            name = author.findtext(f"{ATOM_NS}name")
            if name:
                authors.append(_clean_text(name))

        pdf_url = ""
        for link in entry.findall(f"{ATOM_NS}link"):
            attrs = link.attrib
            if attrs.get("title") == "pdf" or attrs.get("type") == "application/pdf":
                pdf_url = attrs.get("href", "")
                break

        papers.append(
            {
                "title": title,
                "authors": authors,
                "summary": summary,
                "published": published,
                "abs_url": abs_url,
                "pdf_url": pdf_url,
            }
        )

    return papers
