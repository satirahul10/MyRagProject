
"""Test retry behaviour without making real API calls."""

import asyncio

from pipeline.models import Answer, Question
from pipeline import pipeline


async def main():
    # Count how many times the simulated model call is attempted.
    attempts = 0

    # Keep a reference to the original function so we can restore it.
    original_ask_llm = pipeline.ask_llm

    async def fake_ask_llm(q: Question) -> Answer:
        """Simulate two temporary failures followed by success."""
        nonlocal attempts
        attempts += 1

        # The first two attempts simulate a temporary network failure.
        if attempts <= 2:
            raise pipeline.APIConnectionError(
                request=None
            )

        # The third attempt returns a simulated successful answer.
        return Answer(
            question=q.text,
            text="RAG combines retrieval with generation.",
            cost_usd=0.00001,
            latency_s=0.1,
        )

    try:
        # Replace the real model call temporarily with our simulation.
        pipeline.ask_llm = fake_ask_llm

        question = Question(text="What is RAG?")

        # Run the actual retry function against the simulated failures.
        answer = await pipeline.ask_llm_with_retry(question)

        print("ANSWER:", answer.text)
        print("ATTEMPTS:", attempts)
        print("RETRIES:", answer.retries)

    finally:
        # Restore the real model call even if the test fails.
        pipeline.ask_llm = original_ask_llm


if __name__ == "__main__":
    asyncio.run(main())
