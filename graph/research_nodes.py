import uuid

from graph.research_state import ResearchState
from agents.planner_agent import create_search_query
from agents.search_agent import run_search_agent
from agents.summarizer_agent import summarize_paper
from agents.critic_agent import critique_summaries
from agents.comparer_agent import compare_papers
from agents.report_agent import write_final_report, write_no_results_report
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


def summarize_node(state: ResearchState) -> ResearchState:
    papers = state.get("papers", [])
    use_pdf_text = state.get("use_pdf_text", False)
    summarized_papers = []

    for paper in papers:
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
        summarized_papers.append(paper)

    return {"papers": summarized_papers}


def improve_summaries_node(state: ResearchState) -> ResearchState:
    """Run a second summarization pass if the critic says the summaries are weak."""
    papers = state.get("papers", [])
    improved = []

    for paper in papers:
        previous_summary = paper.get("ai_summary", "")
        pdf_text = " ".join(page.get("text", "") for page in paper.get("pdf_pages", []))
        paper["ai_summary"] = summarize_paper(
            paper,
            pdf_text=pdf_text,
            previous_summary=previous_summary,
        )
        improved.append(paper)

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
        }

    result = critique_summaries(papers)
    return {
        "critic_quality": result["quality"],
        "critic_feedback": result["feedback"],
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


def no_results_report_node(state: ResearchState) -> ResearchState:
    final_report = write_no_results_report(
        user_topic=state["topic"],
        search_query=state.get("search_query", state["topic"]),
    )
    return {"final_report": final_report}
