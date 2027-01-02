"""Build the prompt from retrieved chunks and answer with a local model via Ollama."""

import os

from ingest.chunker import Chunk
from llm.calculate import calculate, needs_calculation
from llm.verify import verify_numbers

SYSTEM_PROMPT = (
    "You answer questions about bank annual reports. "
    "Use only the provided context and cite sources as [source, page]. "
    "When you calculate a figure, also state the figures it is based on. "
    "If the context does not contain the answer, say so."
)


MODEL = os.environ.get("LLM_MODEL", "llama3.2")  # any model pulled into Ollama
MAX_ANSWER_TOKENS = 512  # small models can loop forever; normal answers stay well under this


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(
        f"[{c.source}, {c.page_number}]\n" + (f"Section: {c.section}\n" if c.section else "") + c.text
        for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {question}"


def answer(question: str, chunks: list[Chunk], model: str = MODEL) -> dict:
    """Return the answer, a check of its figures and its chunks. Needs a running Ollama server."""
    if not chunks:
        return {"answer": "The documents do not contain the answer.", "numbers": verify_numbers("", []), "sources": []}
    import ollama

    def ask(prompt: str, schema: dict | None = None) -> str:
        response = ollama.chat(model=model, format=schema, messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ], options={"temperature": 0, "num_predict": MAX_ANSWER_TOKENS})
        return response["message"]["content"]

    prompt = build_prompt(question, chunks)
    text = calculate(prompt, chunks, ask) if needs_calculation(question) else ask(prompt)
    sources = [{"source": c.source, "page": c.page_number, "chunk_id": c.chunk_id} for c in chunks]
    return {"answer": text, "numbers": verify_numbers(text, chunks), "sources": sources}
