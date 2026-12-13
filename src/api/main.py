"""The capstone's API (Week 3): Week 2's pipeline behind a stable HTTP contract (ADR 0002).

Run it from the repo root:   uvicorn src.api.main:app --port 8000
Try it in a browser:         http://localhost:8000/docs
"""
import asyncio

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from collections import Counter

from src.pipeline import pipeline
from src.pipeline.models import Question as PipelineQuestion



class Question(BaseModel):
    """What a caller sends. Public contract: ADR 0002."""
    question: str = Field(min_length=1)


class Answer(BaseModel):
    """What a caller gets back from /ask_batched. Public contract: ADR 0002."""
    content: str
    cost_usd: float
    retries: int


app = FastAPI(title="Capstone API", version="1.0.0")


@app.get("/health")
async def health():
    return {"status": "ok"}


async def answer(q: Question):
    """Translate the public question for the pipeline, with retries. A lasting failure becomes a 502."""
    try:
        return await pipeline.ask_llm_with_retry(PipelineQuestion(text=q.question))
    except Exception as exc:
        raise HTTPException(status_code=502,
                            detail=f"model call failed: {type(exc).__name__}") from exc


@app.post("/ask_batched", response_model=Answer)
async def ask_batched(q: Question) -> Answer:
    """The whole answer as one JSON object."""
    a = await answer(q)
    return Answer(content=a.text, cost_usd=a.cost_usd, retries=a.retries)


async def words(text: str):
    """Yield the answer a word at a time. Week 4 streams from the model itself."""
    for i, word in enumerate(text.split(" ")):
        yield word if i == 0 else " " + word
        await asyncio.sleep(0.05)


@app.post("/ask")
async def ask(q: Question):
    """The answer as a text stream. Errors are raised before the stream starts."""
    a = await answer(q)
    return StreamingResponse(words(a.text), media_type="text/plain")


# ============================================================
# WEEK 3 - DAY 2
# PRACTICE: REQUEST METRICS
#
# Purpose:
# Count incoming requests by endpoint and expose the totals.
#
# Concepts:
#   1. Counter stores endpoint request counts.
#   2. Middleware observes requests before endpoint handling.
#   3. /metrics exposes the counts as JSON.
# ============================================================

endpoint_counts = Counter()


@app.middleware("http")
async def count_requests(request: Request, call_next):
    endpoint_counts[request.url.path] += 1
    response = await call_next(request)
    return response


@app.get("/metrics")
async def metrics():
    return {
        "endpoints": dict(endpoint_counts),
        "total": sum(endpoint_counts.values()),
    }
