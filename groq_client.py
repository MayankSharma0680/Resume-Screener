from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL


_client = Groq(api_key=GROQ_API_KEY)


def chat(system_prompt: str, user_message: str, temperature: float = 0.2) -> str:
    """Single-turn chat helper wrapping the Groq API."""
    response = _client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=temperature,
        max_tokens=2048,
    )
    return response.choices[0].message.content.strip()