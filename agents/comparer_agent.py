from services.gemini_service import generate_text


def compare_papers(papers: list[dict], critic_feedback: str = "") -> str:
    """Comparison Agent: compare all summarized papers."""
    paper_notes = []

    for index, paper in enumerate(papers, start=1):
        paper_notes.append(
            f"""
Paper {index}
Title: {paper.get("title")}
Published: {paper.get("published")}
Summary:
{paper.get("ai_summary", "")}
URL: {paper.get("abs_url")}
"""
        )

    prompt = f"""
You are a research comparison agent.

Compare these computer science papers.

{chr(10).join(paper_notes)}

Critic feedback to consider:
{critic_feedback}

Return:
1. A markdown comparison table with columns:
   Paper, Main Problem, Method, Evaluation, Strength, Weakness
2. Similarities
3. Differences
4. Which paper is best for a student project and why
"""

    return generate_text(prompt, temperature=0.2)
