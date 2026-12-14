from langgraph.graph import StateGraph, START, END

from graph.research_state import ResearchState
from graph.research_nodes import (
    planner_node,
    search_node,
    fallback_search_node,
    summarize_node,
    improve_summaries_node,
    critic_node,
    parallel_finish_node,
    compare_and_report_node,
    index_chunks_node,
    no_results_report_node,
)


def route_after_search(state: ResearchState) -> str:
    papers = state.get("papers", [])
    retry_count = state.get("retry_count", 0)

    if papers:
        return "summarize"

    if retry_count < 1:
        return "fallback_search"

    return "no_results_report"


def route_after_critic(state: ResearchState) -> str:
    quality = state.get("critic_quality", "Medium")
    retry_count = state.get("summary_retry_count", 0)

    if quality == "Weak" and retry_count < 1:
        return "improve_summaries"

    return "parallel_finish"


def create_research_graph():
    """
    LangGraph workflow:

    START -> planner -> search -> conditional search route
    -> summarize (parallel) -> critic -> conditional critic route
    -> [parallel: index_chunks + compare_and_report] -> END
    """
    graph_builder = StateGraph(ResearchState)

    graph_builder.add_node("planner", planner_node)
    graph_builder.add_node("search", search_node)
    graph_builder.add_node("fallback_search", fallback_search_node)
    graph_builder.add_node("summarize", summarize_node)
    graph_builder.add_node("improve_summaries", improve_summaries_node)
    graph_builder.add_node("critic", critic_node)
    graph_builder.add_node("parallel_finish", parallel_finish_node)
    graph_builder.add_node("compare_and_report", compare_and_report_node)
    graph_builder.add_node("index_chunks", index_chunks_node)
    graph_builder.add_node("no_results_report", no_results_report_node)

    graph_builder.add_edge(START, "planner")
    graph_builder.add_edge("planner", "search")

    graph_builder.add_conditional_edges(
        "search",
        route_after_search,
        {
            "summarize": "summarize",
            "fallback_search": "fallback_search",
            "no_results_report": "no_results_report",
        },
    )

    graph_builder.add_conditional_edges(
        "fallback_search",
        route_after_search,
        {
            "summarize": "summarize",
            "fallback_search": "fallback_search",
            "no_results_report": "no_results_report",
        },
    )

    graph_builder.add_edge("summarize", "critic")

    graph_builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "improve_summaries": "improve_summaries",
            "parallel_finish": "parallel_finish",
        },
    )

    graph_builder.add_edge("improve_summaries", "parallel_finish")
    graph_builder.add_edge("parallel_finish", "compare_and_report")
    graph_builder.add_edge("parallel_finish", "index_chunks")
    graph_builder.add_edge("compare_and_report", END)
    graph_builder.add_edge("index_chunks", END)
    graph_builder.add_edge("no_results_report", END)

    return graph_builder.compile()
