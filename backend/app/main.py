
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.services.retrieval_service import get_retrieval_service

from app.services.answer_generation_service import (
    AnswerGenerationError,
    get_answer_generation_service,
)

app = FastAPI(
    title="DevDocs Intelligence API",
    description="Evidence-grounded technical documentation search",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    method: Literal["bm25", "semantic", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)

class AnswerRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    method: Literal["bm25", "semantic", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)

@app.get("/")
def root():
    return {
        "message": "DevDocs Intelligence API is running!",
        "version": "0.2.0",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/query")
def query_documents(request: QueryRequest):
    service = get_retrieval_service()

    results = service.search(
        query=request.question,
        method=request.method,
        top_k=request.top_k,
    )

    return {
        "question": request.question,
        "method": request.method,
        "result_count": len(results),
        "results": results,
    }

@app.post("/answer")
async def answer_question(request: AnswerRequest):
    # Step 1: Retrieve relevant documentation.
    retriever = get_retrieval_service()

    results = retriever.search(
        query=request.question,
        method=request.method,
        top_k=request.top_k,
    )

    # Step 2: Generate an evidence-grounded answer.
    generator = get_answer_generation_service()

    try:
        generated = await generator.generate(
            question=request.question,
            passages=results,
        )

    except AnswerGenerationError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    # Step 3: Return answer, citations and retrieval metadata.
    return {
        "question": request.question,
        "method": request.method,
        "model": generator.model,
        "answer": generated["answer"],
        "retrieved_count": len(results),
        "citations": generated["citations"],
        "citation_warning": generated["citation_warning"],
        "abstained": generated["abstained"],
    }