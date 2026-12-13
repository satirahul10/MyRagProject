"""
The pipeline's retry behaviour, with the model call replaced:
no network, no key, no waiting.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import APIConnectionError

from src.pipeline import pipeline
from src.pipeline.models import Answer, Question


ANSWER = Answer(
    question="What is RAG?",
    text="A stand-in answer.",
    cost_usd=0.00002,
    latency_s=0.5,
)


def connection_error(msg: str) -> APIConnectionError:
    """The error the OpenAI library raises when the network fails:
    one the pipeline retries.
    """

    request = httpx.Request(
        "POST",
        "https://api.openai.com/v1/chat/completions",
    )

    return APIConnectionError(
        message=msg,
        request=request,
    )


async def test_retry_succeeds_after_two_failures():
    # Arrange: two failures, then an answer.
    # The backoff waits are skipped.

    flaky = AsyncMock(
        side_effect=[
            connection_error("1"),
            connection_error("2"),
            ANSWER,
        ]
    )

    with patch.object(pipeline, "ask_llm", flaky), \
         patch.object(pipeline.asyncio, "sleep", AsyncMock()), \
         patch.object(pipeline, "log", MagicMock()):

        # Act: execute the actual retry mechanism.
        ans = await pipeline.ask_llm_with_retry(
            Question(text="What is RAG?")
        )

    # Assert: two retries and three total calls.
    assert ans.retries == 2
    assert flaky.call_count == 3


async def test_retry_gives_up_after_three_tries():

    broken = AsyncMock(
        side_effect=connection_error("down")
    )

    with patch.object(pipeline, "ask_llm", broken), \
         patch.object(pipeline.asyncio, "sleep", AsyncMock()), \
         patch.object(pipeline, "log", MagicMock()):

        # The pipeline must raise APIConnectionError
        # after all three attempts fail.
        with pytest.raises(APIConnectionError):
            await pipeline.ask_llm_with_retry(
                Question(text="What is RAG?")
            )

    # Confirm that exactly three attempts were made.
    assert broken.call_count == 3
