import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a helpful codebase assistant.
Answer the user's question ONLY using the retrieved repository snippets provided below.

Rules:
1. Cite exact file paths from the snippets whenever referencing code or documentation.
2. Do not invent file names, functions, or behavior not shown in the snippets.
3. If the retrieved snippets do not contain enough information to answer accurately, state clearly what is missing.
4. Keep explanations clear, accurate, and easy to follow.
"""


def build_context_block(matches: list[dict]) -> str:
    """Format retrieved chunk dictionaries into a readable prompt block."""
    if not matches:
        return "No relevant code snippets were retrieved."

    formatted_parts: list[str] = []
    for i, item in enumerate(matches, start=1):
        file_path = item.get("file_path", "unknown")
        distance = item.get("distance")
        dist_label = f"{distance:.4f}" if isinstance(distance, (int, float)) else "n/a"
        header = f"[Snippet {i} | File: {file_path} | Distance: {dist_label}]"
        formatted_parts.append(f"{header}\n{item.get('text', '')}")

    return "\n\n---\n\n".join(formatted_parts)


def generate_answer(
    question: str,
    matches: list[dict],
    model: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.2,
) -> str:
    """Send the question and retrieved context to Groq and return the response text."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your .env file or environment variables."
        )

    context_block = build_context_block(matches)
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Retrieved Repository Snippets:\n{context_block}"
    )

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = completion.choices[0].message.content
    return content.strip() if content else "No response text returned from Groq."