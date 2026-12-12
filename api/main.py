"""FastAPI service exposing the RAG pipeline (1/7)."""

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="fin-rag")


class Question(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(payload: Question) -> dict:
    # 调用 llm.answer.answer(payload.question)
    raise NotImplementedError
