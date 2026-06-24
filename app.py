import streamlit as st
import pandas as pd

from config import APP_NAME, GEMINI_API_KEY
from pipeline.research_pipeline import run_research_pipeline
from rag.rag_qa import answer_followup_question
from evaluation.simple_eval import simple_rag_evaluation

st.set_page_config(page_title=APP_NAME, page_icon="🧠", layout="wide")

st.title("🧠 LangGraph RAG Research Assistant")
st.write(
    "A free-first multi-agent research assistant using LangGraph, arXiv, Gemini, "
    "ChromaDB, and RAG follow-up Q&A."
)

with st.sidebar:
    st.header("Settings")

    max_results = st.slider(
        "Number of papers",
        min_value=1,
        max_value=5,
        value=3,
        help="Start with 3 to reduce Gemini API usage.",
    )

    use_pdf_text = st.checkbox(
        "Use PDF text instead of only abstracts",
        value=False,
        help="Better RAG context, but slower and uses more processing.",
    )

    st.markdown("---")
    st.caption("Workflow: Planner → Search → Summarizer → Critic Loop → Compare → ChromaDB → Report")

if not GEMINI_API_KEY:
    st.warning("GEMINI_API_KEY is missing. Create a .env file using .env.example.")

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_qa" not in st.session_state:
    st.session_state.last_qa = None

# -----------------------------
# Research workflow section
# -----------------------------

topic = st.text_input(
    "Enter a research topic",
    placeholder="Example: retrieval augmented generation evaluation",
)

run_button = st.button("Run LangGraph Research Assistant", type="primary")

if run_button:
    if not topic.strip():
        st.error("Please enter a research topic.")
        st.stop()

    if not GEMINI_API_KEY:
        st.error("Please add GEMINI_API_KEY to your .env file first.")
        st.stop()

    status_box = st.empty()

    def show_progress(message: str):
        status_box.info(message)

    try:
        result = run_research_pipeline(
            user_topic=topic,
            max_results=max_results,
            use_pdf_text=use_pdf_text,
            progress_callback=show_progress,
        )

        st.session_state.last_result = result
        st.session_state.last_qa = None
        status_box.success("LangGraph RAG workflow completed.")

    except Exception as error:
        st.error("Something went wrong.")
        st.exception(error)

result = st.session_state.last_result

if result:
    st.subheader("LangGraph Workflow")
    st.code(
        "START → planner → search → summarize → critic → improve-if-weak → compare → index_chunks → report → END",
        language="text",
    )

    st.subheader("Search Query Used")
    st.code(result.get("search_query", ""))

    papers = result.get("papers", [])

    if papers:
        col1, col2, col3 = st.columns(3)
        col1.metric("Papers", len(papers))
        col2.metric("Indexed Chunks", result.get("indexed_chunk_count", 0))
        col3.metric("Critic Quality", result.get("critic_quality", "N/A"))

        st.subheader("Papers Found")
        paper_table = pd.DataFrame(
            [
                {
                    "Title": paper["title"],
                    "Published": paper["published"],
                    "Authors": ", ".join(paper["authors"][:3]),
                    "URL": paper["abs_url"],
                }
                for paper in papers
            ]
        )
        st.dataframe(paper_table, use_container_width=True)

        st.subheader("AI Summaries")
        for index, paper in enumerate(papers, start=1):
            with st.expander(f"{index}. {paper['title']}"):
                st.write(f"**Published:** {paper['published']}")
                st.write(f"**Authors:** {', '.join(paper['authors'])}")
                st.write(f"**Paper URL:** {paper['abs_url']}")
                if paper.get("pdf_error"):
                    st.warning(f"PDF read failed: {paper['pdf_error']}")
                st.markdown(paper.get("ai_summary", ""))

        st.subheader("Critic Feedback")
        st.markdown(result.get("critic_feedback", ""))

        st.subheader("Comparison")
        st.markdown(result.get("comparison", ""))

    st.subheader("Final Research Report")
    st.markdown(result.get("final_report", ""))

    st.download_button(
        label="Download Report as Markdown",
        data=result.get("final_report", ""),
        file_name="research_report.md",
        mime="text/markdown",
    )

    errors = result.get("errors", [])
    if errors:
        st.subheader("Errors / Warnings")
        for error in errors:
            st.warning(error)

    # -----------------------------
    # RAG follow-up Q&A section
    # -----------------------------
    if result.get("indexed_chunk_count", 0) > 0:
        st.markdown("---")
        st.header("🔎 RAG Follow-up Q&A")
        st.write("Ask questions using the indexed paper chunks in ChromaDB.")

        followup_question = st.text_input(
            "Ask a follow-up question",
            placeholder="Example: Which paper has the strongest evaluation method?",
        )

        answer_button = st.button("Answer with RAG")

        if answer_button:
            if not followup_question.strip():
                st.error("Please enter a follow-up question.")
            else:
                with st.spinner("Retrieving chunks and generating answer..."):
                    qa_result = answer_followup_question(
                        collection_name=result["collection_name"],
                        question=followup_question,
                        n_results=5,
                    )
                    qa_result["question"] = followup_question
                    st.session_state.last_qa = qa_result

        qa_result = st.session_state.last_qa

        if qa_result:
            st.subheader("RAG Answer")
            st.markdown(qa_result["answer"])

            st.subheader("Retrieved Citation Chunks")
            for source in qa_result.get("sources", []):
                metadata = source["metadata"]
                with st.expander(
                    f"{source['source_id']} — Paper {metadata.get('paper_index')}: {metadata.get('title')}"
                ):
                    st.write(f"**Source:** {metadata.get('source')}")
                    st.write(f"**Page:** {metadata.get('page')}")
                    st.write(f"**URL:** {metadata.get('url')}")
                    st.write(f"**Distance:** {source.get('distance')}")
                    st.write(source["text"])

            if st.button("Evaluate RAG Answer"):
                with st.spinner("Evaluating answer..."):
                    evaluation = simple_rag_evaluation(
                        question=qa_result.get("question", ""),
                        answer=qa_result.get("answer", ""),
                        sources=qa_result.get("sources", []),
                    )

                st.subheader("Simple RAG Evaluation")
                st.write(f"Has retrieved sources: {evaluation['has_sources']}")
                st.write(f"Uses source citations: {evaluation['has_source_citations']}")
                st.write(f"Answer length OK: {evaluation['answer_length_ok']}")
                st.markdown(evaluation["llm_feedback"])
