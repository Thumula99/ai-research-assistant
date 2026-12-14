import re
from services.gemini_service import generate_text


def critique_summaries(papers: list[dict]) -> dict:
    """
    Critic Agent: review whether summaries are useful enough.
    Returns a dict with quality, feedback, and 0-based weak_indices.
    """
    notes = []

    for index, paper in enumerate(papers, start=1):
        notes.append(
            f"""
Paper {index}: {paper.get("title")}
Summary:
{paper.get("ai_summary", "")}
"""
        )

    prompt = f"""
You are a strict research quality critic.

Review these AI-generated paper summaries.

{chr(10).join(notes)}

Return exactly this format:

QUALITY: Good, Medium, or Weak
WEAK_PAPERS: comma-separated paper numbers that are weak (e.g. 2, 3), or None
FEEDBACK:
- Missing information
- Unsupported claims warning
- How to improve final report

Rules:
- Use QUALITY: Weak only if most summaries are vague or unusable.
- Use QUALITY: Medium if usable but missing details.
- Use QUALITY: Good if the summaries are clear enough for a student report.
"""

    feedback = generate_text(prompt, temperature=0.1)

    quality = "Medium"
    lower = feedback.lower()
    if "quality: good" in lower:
        quality = "Good"
    elif "quality: weak" in lower:
        quality = "Weak"
    elif "quality: medium" in lower:
        quality = "Medium"

    weak_indices: list[int] = []
    match = re.search(r"weak_papers\s*:\s*(.+)", feedback, re.IGNORECASE)
    if match:
        raw = match.group(1).strip().lower()
        if "none" not in raw:
            for num_str in re.findall(r"\d+", raw):
                idx = int(num_str) - 1
                if 0 <= idx < len(papers) and idx not in weak_indices:
                    weak_indices.append(idx)

    return {"quality": quality, "feedback": feedback, "weak_indices": weak_indices}
