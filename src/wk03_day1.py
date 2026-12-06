"""
Week 3 Day 1 — FastAPI and Streaming
Section 1: A minimum app, called from Python.
Run from the repository root:
    python -m src.wk03_day1
"""

import asyncio, json, os, sys, time

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


# --------------------------------------------------
# Section 1.1 — Request and response models
# --------------------------------------------------

class Question(BaseModel):
    question: str = Field(min_length=1)


class Answer(BaseModel):
    content: str
    cost_usd: float
    retries: int


# --------------------------------------------------
# Section 1.2 — Stand-in model
# --------------------------------------------------

async def stand_in_model(question: str) -> str:
    await asyncio.sleep(0.3)

    return (
        "RAG retrieves passages from your documents "
        "and gives them to the model."
    )


# --------------------------------------------------
# Section 1.3 — FastAPI application and endpoints
# --------------------------------------------------

app = FastAPI(title="Demo API", version="1.0.0")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ask_batched", response_model=Answer)
async def ask_batched(q: Question) -> Answer:
    text = await stand_in_model(q.question)

    return Answer(
        content=text,
        cost_usd=0.0,
        retries=0,
    )


# --------------------------------------------------
# Section 4.1 — Async generator
# --------------------------------------------------

async def words(text: str):
    for i, word in enumerate(text.split(" ")):
        yield word if i == 0 else " " + word
        await asyncio.sleep(0.05)


# --------------------------------------------------
# Section 4.2 — Streaming endpoint
# --------------------------------------------------

@app.post("/ask")
async def ask(q: Question):
    text = await stand_in_model(q.question)
    return StreamingResponse(
        words(text),
        media_type="text/plain",
    )

# --------------------------------------------------
# Section 1.4 — In-process HTTP client
# --------------------------------------------------

def demo_client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://demo",
    )


async def main():
    # Show the registered endpoints
    routes = [
        f"{sorted(route.methods)[0]} {route.path}"
        for route in app.routes
        if route.path in ("/health", "/ask_batched")
    ]

    print("Registered endpoints:")
    print(routes)

    # Call the API without starting a server
    async with demo_client() as client:
        response = await client.get("/health")
        print(response.status_code, response.json())

        response = await client.post(
            "/ask_batched",
            json={"question": "What is RAG?"},
        )
        print(response.status_code, response.json())

    # --------------------------------------------------
    # Section 2 — Pydantic validation: 422 responses
    # --------------------------------------------------

    bad = {
        "empty body     ": json.dumps({}),
        "wrong field    ": json.dumps({"q": "What is the leave policy?"}),
        "wrong type     ": json.dumps({"question": 42}),
        "empty question ": json.dumps({"question": ""}),
        "broken JSON    ": '{"question": "What is the leave policy?"',
    }

    print("\nSection 2 — Invalid requests:")

    async with demo_client() as client:
        for name, body in bad.items():
            response = await client.post(
                "/ask_batched",
                content=body,
                headers={"Content-Type": "application/json"},
            )

            error = response.json()["detail"][0]

            print(
                f"{name}: {response.status_code} · "
                f"{error['type']:<18} · {error['msg']}"
            )

    # --------------------------------------------------
    # Section 3 — The contract is the documentation
    # --------------------------------------------------

    print("\nSection 3 — OpenAPI documentation:")

    async with demo_client() as client:
        response = await client.get("/openapi.json")
        schema = response.json()

        print("API title:", schema["info"]["title"])
        print("API version:", schema["info"]["version"])

        for path, methods in schema["paths"].items():
            for method, details in methods.items():
                print(
                    method.upper(),
                    path,
                    "—",
                    details.get("summary", ""),
                )

    # --------------------------------------------------
    # Section 4.3 — Call the streaming endpoint
    # --------------------------------------------------

    print("\nSection 4 — Streaming response:")

    async with demo_client() as client:
        response = await client.post(
            "/ask",
            json={"question": "What is RAG?"},
        )

        print(response.status_code, response.headers["content-type"])
        print(repr(response.text))


    # --------------------------------------------------
    # Section 4.4 — Measure the generator timing
    # --------------------------------------------------

    print("\nSection 4 — Streaming timing:")

    t0 = time.perf_counter()
    text = await stand_in_model("What is RAG?")

    async for piece in words(text):
        print(f"{time.perf_counter() - t0:5.2f} s  {piece!r}")

if __name__ == "__main__":
    asyncio.run(main())
