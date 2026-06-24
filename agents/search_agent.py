from services.arxiv_service import search_arxiv


def run_search_agent(search_query: str, max_results: int = 3) -> list[dict]:
    """Search Agent: search arXiv papers."""
    return search_arxiv(search_query, max_results=max_results)
