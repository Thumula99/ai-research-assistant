from services.gemini_service import generate_text


def create_search_query(user_topic: str) -> str:
    """Planner Agent: turn a casual topic into a better arXiv query."""
    prompt = f"""
You are a research query planning agent.

The user wants computer science research papers.

User topic:
{user_topic}

Create ONE short arXiv search query.
Rules:
- Use technical keywords.
- Do not write a sentence.
- Do not include explanations.
- Maximum 10 words.

Return only the query.
"""

    try:
        query = generate_text(prompt, temperature=0.1)
        query = query.replace('"', "").replace("Query:", "").strip()
        return query or user_topic.strip()
    except Exception:
        return user_topic.strip()
