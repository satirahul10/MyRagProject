"""
The public contract (ADR 0002), with the model call replaced:
no network, no key.
"""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app
from src.pipeline import pipeline
from src.pipeline.models import Answer


client = TestClient(app)

ANSWER = Answer(
    question="What is RAG?",
    text="RAG grounds answers in documents.",
    cost_usd=0.00002,
    latency_s=0.5,
)


def test_ask_batched_returns_the_contract():
    with patch.object(
        pipeline,
        "ask_llm",
        AsyncMock(return_value=ANSWER),
    ):
        r = client.post(
            "/ask_batched",
            json={"question": "What is RAG?"},
        )

    assert r.status_code == 200
    assert r.json() == {
        "content": "RAG grounds answers in documents.",
        "cost_usd": 0.00002,
        "retries": 0,
    }


def test_ask_streams_the_answer_text():
    # words is wrapped, not replaced: it still streams,
    # and the test can see that /ask used it.
    with patch.object(
        pipeline,
        "ask_llm",
        AsyncMock(return_value=ANSWER),
    ), patch.object(
        main,
        "words",
        MagicMock(side_effect=main.words),
    ) as words:

        r = client.post(
            "/ask",
            json={"question": "What is RAG?"},
        )

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert r.text == "RAG grounds answers in documents."

    words.assert_called_once_with(
        "RAG grounds answers in documents."
    )


def test_missing_question_is_422():
    r = client.post("/ask", json={})

    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == [
        "body",
        "question",
    ]


def test_empty_question_is_422():
    r = client.post(
        "/ask_batched",
        json={"question": ""},
    )

    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "string_too_short"


def test_health_returns_ok():
    r = client.get("/health")

    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
