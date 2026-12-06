import os
from groq import Groq

DEFAULT_MODEL = "openai/gpt-oss-120b"


def generate_answer(
    question: str,
    chunks: list[dict],
    model: str = DEFAULT_MODEL,
) -> str:
    """Generate a grounded answer from retrieved repository chunks using Groq."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment or .env.")

    if not chunks:
        return "No relevant repository snippets were retrieved to answer your question."

    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        file_path = chunk.get("file_path", "unknown")
        chunk_index = chunk.get("chunk_index", 0)
        text = chunk.get("text", "")
        context_blocks.append(
            f"[Snippet {idx} | File: {file_path} | Chunk: {chunk_index}]\n{text}"
        )

    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a helpful code and repository assistant. Answer the user's question "
        "using the provided repository snippets. Synthesize clues across README files, "
        "configuration/dependency files, and source code imports or tools when present. "
        "Cite the relevant file paths when mentioning facts. Only say information is missing "
        "if none of the snippets contain relevant details."
    )

    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Retrieved Repository Snippets:\n{context_str}"
    )

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    content = completion.choices[0].message.content
    return content.strip() if content else "No response text returned by the model."