"""Build the prompt from retrieved chunks and answer with a local model via Ollama (1/2)."""

from ingest.chunker import Chunk

SYSTEM_PROMPT = (
    "You answer questions about bank annual reports. "
    "Use only the provided context and cite sources as [source, page]. "
    "If the context does not contain the answer, say so."
)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    raise NotImplementedError


def answer(question: str, model: str = "llama3.2") -> dict:
    # 返回 {"answer": ..., "sources": [...]}
    raise NotImplementedError
