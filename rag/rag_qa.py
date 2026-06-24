from services.gemini_service import generate_text
from rag.vector_store import query_chunks


def answer_followup_question(collection_name: str, question: str, n_results: int = 5) -> dict:
    """
    RAG follow-up Q&A:
    1. Retrieve relevant chunks from ChromaDB.
    2. Ask Gemini to answer using only those chunks.
    3. Return answer + sources.
    """
    sources = query_chunks(collection_name, question, n_results=n_results)

    if not sources:
        return {
            "answer": "I could not find relevant indexed chunks for this question.",
            "sources": [],
        }

    context_blocks = []
    for source in sources:
        metadata = source["metadata"]
        context_blocks.append(
            f"""
[{source['source_id']}]
Paper: {metadata.get('title')}
Paper index: {metadata.get('paper_index')}
Source type: {metadata.get('source')}
Page: {metadata.get('page')}
URL: {metadata.get('url')}
Text:
{source['text']}
"""
        )

    prompt = f"""
You are a careful research assistant.

Answer the user's question using ONLY the provided paper chunks.

User question:
{question}

Retrieved paper chunks:
{chr(10).join(context_blocks)}

Rules:
- If the chunks do not contain enough information, say that clearly.
- Cite sources using [Source 1], [Source 2], etc.
- Do not invent details that are not in the chunks.
- Keep the answer student-friendly.
"""

    answer = generate_text(prompt, temperature=0.15)
    return {"answer": answer, "sources": sources}
