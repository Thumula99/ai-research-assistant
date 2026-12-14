import uuid
from concurrent.futures import ThreadPoolExecutor

from graph.research_state import ResearchState
from agents.planner_agent import create_search_query
from agents.search_agent import run_search_agent
from agents.summarizer_agent import summarize_paper
from agents.critic_agent import critique_summaries
from agents.comparer_agent import compare_papers
from agents.report_agent import (
    compare_and_write_report,
    write_final_report,
    write_no_results_report,
)
from services.pdf_service import download_pdf, extract_pdf_pages, extract_pdf_text
from rag.chunking import build_chunks_from_papers
from rag.vector_store import index_chunks


def planner_node(state: ResearchState) -> ResearchState:
    topic = state["topic"]
    search_query = create_search_query(topic)
    return {
        "search_query": search_query,
        "retry_count": state.get("retry_count", 0),
        "summary_retry_count": state.get("summary_retry_count", 0),
        "errors": state.get("errors", []),
        "collection_name": state.get("collection_name", f"research_{uuid.uuid4().hex[:12]}"),
    }


def search_node(state: ResearchState) -> ResearchState:
    try:
        papers = run_search_agent(
            state["search_query"],
            max_results=state.get("max_results", 3),
        )
        return {"papers": papers}
    except Exception as error:
        errors = state.get("errors", [])
        errors.append(f"Search error: {error}")
        return {"papers": [], "errors": errors}


def fallback_search_node(state: ResearchState) -> ResearchState:
    try:
        papers = run_search_agent(
            state["topic"],
            max_results=state.get("max_results", 3),
        )
        return {
            "search_query": state["topic"],
            "papers": papers,
            "retry_count": state.get("retry_count", 0) + 1,
        }
    except Exception as error:
        errors = state.get("errors", [])
        errors.append(f"Fallback search error: {error}")
        return {
            "papers": [],
            "retry_count": state.get("retry_count", 0) + 1,
            "errors": errors,
        }


def _summarize_single_paper(paper: dict, use_pdf_text: bool) -> dict:
    """Download/extract optional PDF text and summarize one paper."""
    pdf_text = ""

    if use_pdf_text and paper.get("pdf_url"):
        try:
            pdf_path = download_pdf(paper["pdf_url"], paper["title"])
            paper["pdf_pages"] = extract_pdf_pages(pdf_path, max_pages=8)
            pdf_text = extract_pdf_text(pdf_path, max_pages=4)
        except Exception as error:
            paper["pdf_pages"] = []
            paper["pdf_error"] = str(error)
    else:
        paper["pdf_pages"] = []

    paper["ai_summary"] = summarize_paper(paper, pdf_text=pdf_text)
    return paper


def summarize_node(state: ResearchState) -> ResearchState:
    papers = state.get("papers", [])
    if not papers:
        return {"papers": []}

    use_pdf_text = state.get("use_pdf_text", False)
    with ThreadPoolExecutor(max_workers=min(5, len(papers))) as executor:
        summarized_papers = list(
            executor.map(lambda p: _summarize_single_paper(p, use_pdf_text), papers)
        )

    return {"papers": summarized_papers}


def _improve_single_paper(paper: dict) -> dict:
    previous_summary = paper.get("ai_summary", "")
    pdf_text = " ".join(page.get("text", "") for page in paper.get("pdf_pages", []))
    paper["ai_summary"] = summarize_paper(
        paper,
        pdf_text=pdf_text,
        previous_summary=previous_summary,
    )
    return paper


def improve_summaries_node(state: ResearchState) -> ResearchState:
    """Re-summarize only weak papers (or all if unspecified) in parallel."""
    papers = state.get("papers", [])
    if not papers:
        return {"papers": [], "summary_retry_count": state.get("summary_retry_count", 0) + 1}

    weak_indices = set(state.get("weak_paper_indices") or range(len(papers)))
    improved = list(papers)

    targets = [(idx, papers[idx]) for idx in sorted(weak_indices) if 0 <= idx < len(papers)]
    if targets:
        with ThreadPoolExecutor(max_workers=min(5, len(targets))) as executor:
            updated = list(executor.map(lambda item: _improve_single_paper(item[1]), targets))
        for (idx, _), updated_paper in zip(targets, updated):
            improved[idx] = updated_paper

    return {
        "papers": improved,
        "summary_retry_count": state.get("summary_retry_count", 0) + 1,
    }


def critic_node(state: ResearchState) -> ResearchState:
    papers = state.get("papers", [])

    if not papers:
        return {
            "critic_quality": "Weak",
            "critic_feedback": "No papers available to critique.",
            "weak_paper_indices": [],
        }

    result = critique_summaries(papers)
    return {
        "critic_quality": result["quality"],
        "critic_feedback": result["feedback"],
        "weak_paper_indices": result.get("weak_indices", []),
    }


def compare_node(state: ResearchState) -> ResearchState:
    comparison = compare_papers(
        state.get("papers", []),
        critic_feedback=state.get("critic_feedback", ""),
    )
    return {"comparison": comparison}


def index_chunks_node(state: ResearchState) -> ResearchState:
    """Create citation chunks and store them in local ChromaDB."""
    papers = state.get("papers", [])
    collection_name = state.get("collection_name", f"research_{uuid.uuid4().hex[:12]}")

    chunks = build_chunks_from_papers(papers)
    count = index_chunks(collection_name, chunks)

    return {
        "collection_name": collection_name,
        "indexed_chunk_count": count,
    }


def report_node(state: ResearchState) -> ResearchState:
    final_report = write_final_report(
        user_topic=state["topic"],
        search_query=state["search_query"],
        papers=state.get("papers", []),
        comparison=state.get("comparison", ""),
        critic_feedback=state.get("critic_feedback", ""),
        indexed_chunk_count=state.get("indexed_chunk_count", 0),
    )
    return {"final_report": final_report}


def parallel_finish_node(state: ResearchState) -> ResearchState:
    """No-op fan-out node to run RAG indexing and report generation in parallel."""
    return {}


def compare_and_report_node(state: ResearchState) -> ResearchState:
    comparison, final_report = compare_and_write_report(
        user_topic=state["topic"],
        search_query=state["search_query"],
        papers=state.get("papers", []),
        critic_feedback=state.get("critic_feedback", ""),
    )
    return {
        "comparison": comparison,
        "final_report": final_report,
    }


def no_results_report_node(state: ResearchState) -> ResearchState:
    final_report = write_no_results_report(
        user_topic=state["topic"],
        search_query=state.get("search_query", state["topic"]),
    )
    return {"final_report": final_report}
