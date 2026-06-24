from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_MODEL

_client = None


def get_client():
    """Create one Gemini client and reuse it."""
    global _client

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "Missing GEMINI_API_KEY. Create a .env file and add your Gemini API key."
        )

    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)

    return _client


def generate_text(prompt: str, temperature: float = 0.2) -> str:
    """Send a prompt to Gemini and return text."""
    client = get_client()

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )

    return (response.text or "").strip()
