"""Test concurrent batch processing using simulated model responses."""

import asyncio

from pipeline import pipeline
from pipeline.models import Answer, Question


async def main():
    # Prepare three questions for the batch.
    questions = [
        Question(text="What is RAG?"),
        Question(text="What is an embedding?"),
        Question(text="What is a vector database?"),
    ]

    # Save the original function so we can restore it after testing.
    original_ask_llm = pipeline.ask_llm

    # Simulate a successful model response without making API calls.
    async def fake_ask_llm(q: Question) -> Answer:
        return Answer(
            question=q.text,
            text=f"Simulated answer for: {q.text}",
            cost_usd=0.00001,
            latency_s=0.1,
        )

    try:
        # Replace the real model call temporarily.
        pipeline.ask_llm = fake_ask_llm

        # Run the questions through the actual batch and retry logic.
        answers, failed = await pipeline.run_in_batches(questions)

        # Display the batch-processing results.
        print(f"\nAnswered: {len(answers)}")
        print(f"Failed: {len(failed)}")

        for answer in answers:
            print(f"\nQuestion: {answer.question}")
            print(f"Answer: {answer.text}")
            print(f"Retries: {answer.retries}")

    finally:
        # Restore the original model function.
        pipeline.ask_llm = original_ask_llm


if __name__ == "__main__":
    asyncio.run(main())