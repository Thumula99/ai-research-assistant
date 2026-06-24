from graph.research_graph import create_research_graph


def run_research_pipeline(
    user_topic: str,
    max_results: int = 3,
    use_pdf_text: bool = False,
    progress_callback=None,
) -> dict:
    """Run the LangGraph workflow and return the final state."""
    app = create_research_graph()

    initial_state = {
        "topic": user_topic,
        "max_results": max_results,
        "use_pdf_text": use_pdf_text,
        "retry_count": 0,
        "summary_retry_count": 0,
        "errors": [],
    }

    final_state = dict(initial_state)

    node_labels = {
        "planner": "Planner Agent created a better search query.",
        "search": "Search Agent searched arXiv.",
        "fallback_search": "Fallback Search Agent retried with the original topic.",
        "summarize": "Summarizer Agent summarized papers.",
        "critic": "Critic Agent reviewed summary quality.",
        "improve_summaries": "Summary loop improved weak summaries.",
        "compare": "Comparison Agent compared papers.",
        "index_chunks": "ChromaDB indexed citation chunks for RAG follow-up Q&A.",
        "report": "Report Agent wrote the final report.",
        "no_results_report": "No-results Report Agent wrote a fallback report.",
    }

    for event in app.stream(initial_state, stream_mode="updates"):
        for node_name, update in event.items():
            if isinstance(update, dict):
                final_state.update(update)

            if progress_callback:
                progress_callback(node_labels.get(node_name, f"Finished {node_name}."))

    return final_state
