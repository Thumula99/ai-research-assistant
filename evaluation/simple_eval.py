from services.gemini_service import generate_text


def simple_rag_evaluation(question: str, answer: str, sources: list[dict]) -> dict:
    """
    Lightweight evaluation for the student MVP.
    This is not a full RAGAS replacement, but it is useful before adding RAGAS.
    """
    has_sources = len(sources) > 0
    has_source_citations = "[Source" in answer
    answer_length_ok = len(answer.split()) >= 30

    contexts = "\n\n".join(
        f"[{source['source_id']}] {source['text'][:1000]}" for source in sources
    )

    prompt = f"""
You are evaluating a RAG answer.

Question:
{question}

Answer:
{answer}

Retrieved context:
{contexts}

Give scores from 1 to 5:
- Groundedness: Is the answer supported by the context?
- Relevance: Does the answer address the question?
- Clarity: Is the answer easy to understand?

Return exactly this format:
Groundedness: /5
Relevance: /5
Clarity: /5
Comment: one short paragraph
"""

    try:
        llm_feedback = generate_text(prompt, temperature=0.1)
    except Exception as error:
        llm_feedback = f"LLM evaluation failed: {error}"

    return {
        "has_sources": has_sources,
        "has_source_citations": has_source_citations,
        "answer_length_ok": answer_length_ok,
        "llm_feedback": llm_feedback,
    }
