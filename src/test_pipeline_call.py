
"""Verify one real asynchronous OpenAI call through the pipeline."""

import asyncio

from pipeline.models import Question
from pipeline.pipeline import ask_llm


async def main():
    # Create a validated test question.
    question = Question(text="What is RAG in one sentence?")

    # Call the real model through our pipeline.
    answer = await ask_llm(question)

    # Display the response and execution metrics.
    print("\nMODEL ANSWER:")
    print(answer.text)

    print("\nEXECUTION METRICS:")
    print(f"Cost:    ${answer.cost_usd:.6f}")
    print(f"Latency: {answer.latency_s:.2f} seconds")
    print(f"Retries: {answer.retries}")


if __name__ == "__main__":
    # Start the asynchronous event loop for this terminal script.
    asyncio.run(main())
