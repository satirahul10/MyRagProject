# ADR-0002: API Contract v1 — RAG API Capstone

- **Status:** Accepted
- **Date:** 2026-12-13
- **Author:** Rahul Sati

## Context

The Streamlit UI is the primary caller of this API today, while curl and other tools may also use it in the future. The API contract must remain stable so that callers can continue working even when the internal pipeline, prompts, or model implementation changes.

## Decision — contract v1

### `POST /ask` — the answer as a stream

| Request field | Type | Required | Rule |
|---|---|---|---|
| `question` | string | yes | at least 1 character |

Response: `text/plain`, streamed. All the chunks joined together are the full answer.

### `POST /ask_batched` — the answer as one JSON object

Request: the same as `/ask`.

| Response field | Type | Meaning |
|---|---|---|
| `content` | string | the answer |
| `cost_usd` | number | the cost of the model calls for this answer, from token usage |
| `retries` | integer | how many retries the answer needed (0 = first try) |

### `GET /health`

`200` with `{"status": "ok"}` while the service is up.

### Errors

| Status | When | Body |
|---|---|---|
| `422` | the request fails validation (missing, empty or non-string `question`, invalid JSON) | FastAPI's `{"detail": [...]}` |
| `502` | the model call failed on every try | `{"detail": "model call failed: …"}` (the error's type, e.g. `ConnectionError`) |

## Versioning rule

- **No new version** for additive changes: a new response field, a new endpoint, a different model or prompt, retry or logging changes.
- **A new version (v2)** for breaking changes: removing or renaming a field, changing a field's type, making an optional request field required, changing the error shape.
- **Semantic changes count as breaking:** a field that keeps its name but changes its meaning (for example `cost_usd` in cents) is a new version.
- Callers will be notified of v2 through the project README and API documentation, and v1 will remain supported alongside v2 for at least two weeks after v2 is released.

## Consequences

- **Positive:** Callers can rely on a stable API while the internal pipeline, model, and prompts evolve independently.
- **Negative / risks:** Maintaining compatibility requires additional implementation, contract tests, and support for older API versions. Breaking changes cannot be introduced immediately without a migration period.

## Tests that secure this contract

- `tests/test_api.py::test_ask_batched_returns_the_contract`
- `tests/test_api.py::test_ask_streams_the_answer_text`
- `tests/test_api.py::test_missing_question_is_422`
- `tests/test_api.py::test_empty_question_is_422`
- `tests/test_api.py::test_health_returns_ok`

## Next week

Week 4 adds new fields to `Answer` and changes streaming to come directly from the model. These are compatible with contract v1 because adding response fields is additive, and `/ask` continues to return the answer as a `text/plain` stream.
