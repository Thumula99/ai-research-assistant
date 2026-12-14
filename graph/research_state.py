from typing import TypedDict


class ResearchState(TypedDict, total=False):
    """Shared LangGraph state."""
    topic: str
    max_results: int
    use_pdf_text: bool

    search_query: str
    papers: list[dict]

    retry_count: int
    summary_retry_count: int
    critic_quality: str
    critic_feedback: str
    weak_paper_indices: list[int]

    comparison: str
    final_report: str

    collection_name: str
    indexed_chunk_count: int

    errors: list[str]
