"""Build the prompt from retrieved chunks and answer with a local model via Ollama."""

from ingest.chunker import Chunk
from llm.verify import verify_numbers

SYSTEM_PROMPT = (
    "You answer questions about bank annual reports. "
    "Use only the provided context and cite sources as [source, page]. "
    "When you calculate a figure, also state the figures it is based on. "
    "If the context does not contain the answer, say so."
)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[{c.source}, {c.page_number}]\n{c.text}" for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {question}"


def answer(question: str, chunks: list[Chunk], model: str = "llama3.2") -> dict:
    """Return the answer, a check of its figures and its chunks. Needs a running Ollama server."""
    if not chunks:
        return {"answer": "The documents do not contain the answer.", "numbers": verify_numbers("", []), "sources": []}
    import ollama

    response = ollama.chat(model=model, options={"temperature": 0}, messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, chunks)},
    ])
    sources = [{"source": c.source, "page": c.page_number, "chunk_id": c.chunk_id} for c in chunks]
    text = response["message"]["content"]
    return {"answer": text, "numbers": verify_numbers(text, chunks), "sources": sources}
