"""
Week 3 Day 2 - Capstone: Tests, Stress and API Contract.

Follows the instructor's Week 3 Day 2 capstone:
    Step 2 - Automated tests.
    Step 3 - Stress testing.
    Step 4 - ADR 0002: API contract.

The actual API implementation remains in:
    src/api/main.py

The actual pipeline implementation remains in:
    src/pipeline/pipeline.py

The automated tests will remain in:
    tests/test_pipeline.py
    tests/test_api.py

The stress-test findings will be documented in:
    docs/wk3-stress-notes.md

The API contract decision will be documented in:
    docs/adr/0002-api-contract.md
"""

from pathlib import Path

# ============================================================
# WEEK 3 - DAY 2
# SECTION 0: PROJECT PATHS
#
# Purpose:
# Identify the project root and the important files and
# directories involved in the Week 3 capstone.
#
# Concepts:
#   1. Pathlib
#   2. Project Root
#   3. Relative and Absolute Paths
#   4. File and Directory References
# ============================================================

# This file is inside src/.
# Its parent directory is src/.
# Its grandparent directory is the project root.
ROOT = Path(__file__).resolve().parents[1]

# Main application directories.
SRC_DIR = ROOT / "src"
API_DIR = SRC_DIR / "api"
PIPELINE_DIR = SRC_DIR / "pipeline"

# Capstone testing directory.
TESTS_DIR = ROOT / "tests"

# Documentation directories.
DOCS_DIR = ROOT / "docs"
ADR_DIR = DOCS_DIR / "adr"

# Important application and capstone files.
API_FILE = API_DIR / "main.py"
PIPELINE_FILE = PIPELINE_DIR / "pipeline.py"

PYTEST_CONFIG = ROOT / "pytest.ini"
PIPELINE_TEST_FILE = TESTS_DIR / "test_pipeline.py"
API_TEST_FILE = TESTS_DIR / "test_api.py"

STRESS_NOTES_FILE = DOCS_DIR / "wk3-stress-notes.md"
ADR_FILE = ADR_DIR / "0002-api-contract.md"


def show_project_paths() -> None:
    """Display the project locations and current file availability."""

    print("PROJECT ROOT :", ROOT)
    print("API FILE     :", API_FILE.exists())
    print("PIPELINE     :", PIPELINE_FILE.exists())
    print("PYTEST CONFIG:", PYTEST_CONFIG.exists())
    print("TESTS DIR    :", TESTS_DIR.exists())
    print("STRESS NOTES :", STRESS_NOTES_FILE.exists())
    print("ADR 0002     :", ADR_FILE.exists())


if __name__ == "__main__":
    show_project_paths()


# ============================================================
# WEEK 3 - DAY 2
# SECTION 1: STRESS TESTING - FOUR BAD REQUESTS
#
# Purpose:
# Verify that the API rejects malformed requests before
# they reach the model pipeline.
#
# Concepts:
#   1. HTTP Request Validation
#   2. Pydantic Validation
#   3. HTTP 422 Unprocessable Entity
#   4. Missing Required Fields
#   5. Invalid Data Types
#   6. Invalid JSON
# ============================================================

import httpx

API = "http://localhost:8000"


def test_four_bad_requests() -> None:
    """Send four malformed requests to the running API."""

    bad = {
        "empty body": "{}",
        "wrong field": '{"q": "What is RAG?"}',
        "wrong type": '{"question": 42}',
        "broken JSON": '{"question": "What is RAG?"',
    }

    for name, body in bad.items():
        response = httpx.post(
            f"{API}/ask",
            content=body,
            headers={"Content-Type": "application/json"},
        )

        print(
            f"{name:<12} "
            f"{response.status_code} "
            f"{response.json()['detail'][0]['type']}"
        )


if __name__ == "__main__":
    print("\nRunning Section 1: Four Bad Requests")
    test_four_bad_requests()


# ============================================================
# WEEK 3 - DAY 2
# SECTION 2: STRESS TESTING - LONG QUESTION
#
# Purpose:
# Measure how the API handles a long but valid question.
#
# Concepts:
#   1. Long Input
#   2. Character Count
#   3. Request Latency
#   4. Model Token Cost
#   5. Batched JSON Response
# ============================================================

import time


def test_long_question() -> None:
    """Send a 5,000-character question to the running API."""

    long_q = "Please summarize the company policy on remote work. " * 100

    t0 = time.perf_counter()

    response = httpx.post(
        f"{API}/ask_batched",
        json={"question": long_q},
        timeout=120,
    )

    body = response.json()

    print(
        f"{len(long_q):,} characters · "
        f"status {response.status_code} · "
        f"{time.perf_counter() - t0:.1f} s · "
        f"cost ${body.get('cost_usd', 0):.6f}"
    )


if __name__ == "__main__":
    print("\nRunning Section 2: Long Question")
    test_long_question()


# ============================================================
# WEEK 3 - DAY 2
# SECTION 4: STRESS TESTING - CONCURRENT REQUESTS
#
# Purpose:
# Measure API behaviour when 20 requests are sent with
# a maximum concurrency of 5.
#
# Concepts:
#   1. Asynchronous HTTP Requests
#   2. asyncio.gather()
#   3. asyncio.Semaphore()
#   4. Request Latency
#   5. p50 and p95 Percentiles
# ============================================================

import asyncio
import numpy as np


async def one(client, question):
    """Send one request and measure its response time."""

    t0 = time.perf_counter()

    try:
        response = await client.post(
            f"{API}/ask",
            json={"question": question},
        )

        return response.status_code, time.perf_counter() - t0

    except httpx.HTTPError as exc:
        return type(exc).__name__, time.perf_counter() - t0


async def test_concurrent_requests() -> None:
    """Send 20 requests with no more than 5 running concurrently."""

    questions = [
        f"In one sentence, what is {topic}?"
        for topic in (
            "RAG",
            "an embedding",
            "a vector database",
            "chunking",
            "a retriever",
        )
    ] * 4

    semaphore = asyncio.Semaphore(5)

    async def capped(client, question):
        async with semaphore:
            return await one(client, question)

    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=120) as client:
        results = await asyncio.gather(
            *(capped(client, question) for question in questions)
        )

    successful = [
        elapsed
        for status, elapsed in results
        if status == 200
    ]

    print(
        f"{len(successful)}/{len(results)} succeeded "
        f"in {time.perf_counter() - t0:.1f} s"
    )

    if successful:
        print(
            f"latency p50 {np.percentile(successful, 50):.2f} s "
            f"· p95 {np.percentile(successful, 95):.2f} s"
        )

    print(
        "other results:",
        sorted({
            str(status)
            for status, _ in results
            if status != 200
        }) or "none",
    )


if __name__ == "__main__":
    print("\nRunning Section 4: Concurrent Requests")
    asyncio.run(test_concurrent_requests())
