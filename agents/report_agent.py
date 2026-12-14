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


def compare_and_write_report(
    user_topic: str,
    search_query: str,
    papers: list[dict],
    critic_feedback: str = "",
) -> tuple[str, str]:
    """Combined Comparison + Report Agent: produce comparison and final report in one LLM call."""
    references = []
    paper_notes = []

    for index, paper in enumerate(papers, start=1):
        references.append(f"[{index}] {paper.get('title')} — {paper.get('abs_url')}")
        paper_notes.append(
            f"""
[{index}] {paper.get("title")}
Published: {paper.get("published")}
Authors: {", ".join(paper.get("authors", [])[:5])}
URL: {paper.get("abs_url")}
AI Summary:
{paper.get("ai_summary", "")}
"""
        )

    prompt = f"""
You are an AI research assistant and comparison analyst.

User topic:
{user_topic}

Search query used:
{search_query}

Papers:
{chr(10).join(paper_notes)}

Critic feedback to consider:
{critic_feedback}

Produce BOTH sections below using the exact delimiter lines `===COMPARISON===` and `===FINAL_REPORT===`.

===COMPARISON===
1. A markdown comparison table with columns:
   Paper, Main Problem, Method, Evaluation, Strength, Weakness
2. Similarities
3. Differences
4. Which paper is best for a student project and why

===FINAL_REPORT===
Write a professional but student-friendly research report using this structure:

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

    raw = generate_text(prompt, temperature=0.25)

    if "===FINAL_REPORT===" in raw:
        parts = raw.split("===FINAL_REPORT===", maxsplit=1)
        comparison = parts[0].replace("===COMPARISON===", "").strip()
        final_report = parts[1].strip()
    else:
        comparison = ""
        final_report = raw.replace("===COMPARISON===", "").strip()

    return comparison, final_report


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
