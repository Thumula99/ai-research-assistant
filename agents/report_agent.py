from services.gemini_service import generate_text


def write_final_report(
    user_topic: str,
    search_query: str,
    papers: list[dict],
    comparison: str,
    critic_feedback: str = "",
    indexed_chunk_count: int = 0,
) -> str:
    """Report Agent: write the final research report."""
    references = []

    for index, paper in enumerate(papers, start=1):
        references.append(f"[{index}] {paper.get('title')} — {paper.get('abs_url')}")

    paper_summaries = []

    for index, paper in enumerate(papers, start=1):
        paper_summaries.append(
            f"""
[{index}] {paper.get("title")}
Published: {paper.get("published")}
Authors: {", ".join(paper.get("authors", [])[:5])}
AI Summary:
{paper.get("ai_summary", "")}
"""
        )

    prompt = f"""
You are an AI research assistant.

User topic:
{user_topic}

Search query used:
{search_query}

Paper summaries:
{chr(10).join(paper_summaries)}

Critic feedback:
{critic_feedback}

Comparison:
{comparison}

Vector database indexed chunks: {indexed_chunk_count}

Write a professional but student-friendly research report.

Use this structure:

# Research Report

## 1. Topic Overview

## 2. Selected Papers

## 3. Main Technical Ideas

## 4. Comparison Summary

## 5. Best Paper to Start With

## 6. Possible Student Project Idea

## 7. RAG Follow-up Mode
Briefly explain that the user can ask follow-up questions from the indexed paper chunks.

## 8. References

Use numbered references like [1], [2], [3].
Here are the references:
{chr(10).join(references)}
"""

    return generate_text(prompt, temperature=0.25)


def write_no_results_report(user_topic: str, search_query: str) -> str:
    return f"""# Research Report

No papers were found for the topic:

**{user_topic}**

Search query used:

`{search_query}`

Try a more technical topic such as:

- retrieval augmented generation evaluation
- large language model agents software engineering
- vision transformers medical image classification
"""
