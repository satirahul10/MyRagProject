"""Week 2 Day 2 - Batch Pipeline.

Implementation follows the instructor's notebook.
"""
import asyncio
import time
import csv
import sys
import json
import logging
import sqlite3
import numpy as np

from pathlib import Path
from openai import APIConnectionError, InternalServerError, RateLimitError
from pipeline.models import Question, Answer


# ============================================================
# SECTION 0: SETUP
# ============================================================

# Locate the project root.
ROOT = Path(__file__).resolve().parents[1]

# Locate the instructor helper module.
HELPER_DIR = ROOT / "notebook"

if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))

import wk02_helpers as h

print("\nWEEK 2 - DAY 2: SETUP VERIFICATION")
print("-" * 45)
print("Project root :", ROOT)
print("Helper       :", "wk02_helpers imported successfully")
print("Starter questions:", len(h.DEMO_QUESTIONS))
print("-" * 45)

MODEL = "gpt-4o-mini"
PRICE_IN, PRICE_OUT = 0.15, 0.60

# Errors that may succeed if we wait and try again.
RETRYABLE = (
    APIConnectionError,
    RateLimitError,
    InternalServerError,
)

# ============================================================
# SECTION 1: STEP 2a — YOUR QUESTIONS
# ============================================================

def create_questions_csv():
    """Create the starter questions CSV without overwriting existing work."""

    qfile = ROOT / "data" / "questions.csv"

    print("\nSECTION 1: STEP 2a — YOUR QUESTIONS")
    print("-" * 45)

    if qfile.exists():
        print("already there, not overwritten:", qfile.relative_to(ROOT))

    else:
        qfile.parent.mkdir(parents=True, exist_ok=True)

        with open(qfile, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["text"])
            writer.writerows([q] for q in h.DEMO_QUESTIONS)

        print("wrote", qfile.relative_to(ROOT))

    # Read the CSV and count its questions.
    with open(qfile, newline="", encoding="utf-8") as f:
        question_count = sum(1 for _ in csv.DictReader(f))

    print(question_count, "questions")




# SECTION 2: PATTERN 1 — GATHER

async def run_gather_demo():
    """Run ten asynchronous calls concurrently and observe result ordering."""

    print("\nSECTION 2: PATTERN 1 — GATHER")
    print("-" * 45)

    async def call(i):
        await h.fake_ask_llm(
            h.DEMO_QUESTIONS[i],
            latency=1.0 - 0.05 * i
        )
        return i

    t0 = time.perf_counter()

    results = await asyncio.gather(
        *(call(i) for i in range(10))
    )

    print("results :", results)
    print(
        f"elapsed : {time.perf_counter() - t0:.1f} s"
        f"   (one after another: "
        f"{sum(1.0 - 0.05 * i for i in range(10)):.2f} s)"
    )



# SECTION 3: PATTERN 2 — BATCHING

async def run_batching_demo():
    """Compare execution time for different batch sizes."""

    print("\nSECTION 3: PATTERN 2 — BATCHING")
    print("-" * 45)

    async def batched(items, size, fn):
        out = []

        for i in range(0, len(items), size):
            chunk = items[i:i + size]

            out += await asyncio.gather(
                *(fn(x) for x in chunk)
            )

            await asyncio.sleep(0.1)

        return out

    one_call = lambda q: h.fake_ask_llm(q, latency=0.5)

    for size in (20, 5, 1):
        t0 = time.perf_counter()

        answers = await batched(
            h.DEMO_QUESTIONS, size, one_call
        )

        print(
            f"batch size {size:>2}: "
            f"{len(answers)} answers in "
            f"{time.perf_counter() - t0:4.1f} s"
        )



# SECTION 3: PATTERN 3 — RETRY WITH EXPONENTIAL BACKOFF

async def run_retry_demo():
    RETRYABLE = (
        APIConnectionError,
        RateLimitError,
        InternalServerError,
    )

    async def with_retry(fn, *args, tries=3):
        for attempt in range(tries):
            try:
                return await fn(*args)

            except RETRYABLE as exc:
                print(
                    f"  t={time.perf_counter() - T0:3.1f}s  "
                    f"attempt {attempt + 1} failed: {exc}"
                )

                if attempt == tries - 1:
                    raise

                await asyncio.sleep(2 ** attempt)

    print("\nSECTION 3: PATTERN 3 — RETRY WITH BACKOFF")
    print("-" * 55)

    # Test 1: Two failures, then success
    T0 = time.perf_counter()

    reply = await with_retry(
        h.make_flaky(2),
        "What is RAG?",
    )

    print(
        f"  t={time.perf_counter() - T0:3.1f}s  "
        f"succeeded: {reply.text[:40]}"
    )

    # Test 2: All three attempts fail
    print("--- a failure that doesn't go away")

    T0 = time.perf_counter()

    try:
        await with_retry(
            h.make_flaky(3),
            "What is RAG?",
        )
    except h.FakeLLMError as exc:
        print(
            f"  t={time.perf_counter() - T0:3.1f}s  "
            f"gave up: {exc}"
        )

    # Test 3: A non-retryable error
    print("--- a failure that waiting can't fix")

    async def bad_request(question):
        await asyncio.sleep(0.1)
        raise ValueError(
            "bad request: the same input fails the same way every time"
        )

    T0 = time.perf_counter()

    try:
        await with_retry(
            bad_request,
            "What is RAG?",
        )
    except ValueError as exc:
        print(
            f"  t={time.perf_counter() - T0:3.1f}s  "
            f"not retried: {exc}"
        )



# ============================================================
# SECTION 4: LIVE BUILD — STEP 2: JSON LOGS
# ============================================================

class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "ts": round(record.created, 3),
            "level": record.levelname,
            "msg": record.getMessage()
        })


# Create one shared logger at module level.
log = logging.getLogger("demo")
log.setLevel(logging.INFO)

if not log.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    log.addHandler(handler)


def run_live_build_logging_demo():
    print("\nSECTION 4: LIVE BUILD — STEP 2: JSON LOGS")
    print("-" * 55)
    log.info("logger ready")


# ============================================================
# SECTION 4: LIVE BUILD — STEP 3: ONE CALL
# ============================================================

async def ask_llm(q: Question, fail_rate: float = 0.0) -> Answer:
    t0 = time.perf_counter()

    r = await h.fake_ask_llm(q.text, fail_rate=fail_rate)

    ans = Answer(
        question=q.text,
        text=r.text,
        cost_usd=(
            r.prompt_tokens * PRICE_IN
            + r.completion_tokens * PRICE_OUT
        ) / 1_000_000,
        latency_s=time.perf_counter() - t0,
    )

    log.info(f"asked: {q.text[:40]} ({ans.latency_s:.2f}s)")

    return ans


async def run_one_call_demo():
    a = await ask_llm(
        Question(text="What is RAG in one sentence?")
    )

    print(
        a.text,
        "|",
        f"${a.cost_usd:.6f}",
        "| retries",
        a.retries,
    )

# ============================================================
# SECTION 4: LIVE BUILD — STEP 4: RETRY
# ============================================================
async def ask_llm_with_retry(
    q: Question,
    tries: int = 3,
    fail_rate: float = 0.0,
) -> Answer:

    t0 = time.perf_counter()

    for attempt in range(tries):
        try:
            ans = await ask_llm(q, fail_rate=fail_rate)

        except RETRYABLE as exc:
            if attempt == tries - 1:
                log.error(
                    f"gave up after {tries} tries: "
                    f"{q.text[:40]} ({exc!r})"
                )
                raise

            log.warning(
                f"retry {attempt + 1} for: "
                f"{q.text[:40]} ({exc!r})"
            )

            await asyncio.sleep(2 ** attempt)

        except Exception as exc:
            log.error(
                f"not retried: {q.text[:40]} ({exc!r})"
            )
            raise

        else:
            ans.retries = attempt
            ans.latency_s = time.perf_counter() - t0
            return ans

async def run_retry_live_demo():
    print("\nSECTION 4: LIVE BUILD — STEP 4: RETRY")
    print("-" * 55)

    try:
        answer = await ask_llm_with_retry(
            Question(text="Test retry behavior"),
            fail_rate=1.0,
        )
    except APIConnectionError as exc:
        print("Retry test completed:", exc)

    else:
        print(answer.text)
        print(f"Cost: ${answer.cost_usd:.6f}")
        print(f"Latency: {answer.latency_s:.2f} seconds")
        print(f"Retries: {answer.retries}")

# ============================================================
# SECTION 4: LIVE BUILD — STEP 5: BATCHES
# ============================================================

async def run_in_batches(
    questions: list[Question],
    batch_size: int = 5,
    fail_rate: float = 0.0,
):
    answers, failed = [], []

    for i in range(0, len(questions), batch_size):
        chunk = questions[i:i + batch_size]

        log.info(
            f"batch {i // batch_size + 1}: {len(chunk)} questions"
        )

        results = await asyncio.gather(
            *(
                ask_llm_with_retry(q, fail_rate=fail_rate)
                for q in chunk
            ),
            return_exceptions=True,
        )

        for q, r in zip(chunk, results):
            if isinstance(r, BaseException):
                failed.append(q)
            else:
                answers.append(r)

        await asyncio.sleep(0.1)

    return answers, failed


def report(answers, failed, elapsed):
    lat = [a.latency_s for a in answers]

    print(
        f"answered {len(answers)}/{len(answers) + len(failed)} · "
        f"failed {len(failed)} · "
        f"retries {sum(a.retries for a in answers)} · "
        f"{elapsed:.1f} s"
    )

    print(
        f"cost/query ${np.mean([a.cost_usd for a in answers]):.6f} · "
        f"latency p50 {np.percentile(lat, 50):.2f} s · "
        f"p95 {np.percentile(lat, 95):.2f} s"
    )

async def run_batch_demos():
    questions = [
        Question(text=t)
        for t in h.DEMO_QUESTIONS[:10]
    ]

    # First run: no simulated failures.
    print("\nSECTION 4: LIVE BUILD — STEP 5: CLEAN BATCH RUN")
    print("-" * 55)

    h.seed(7)
    t0 = time.perf_counter()

    answers, failed = await run_in_batches(questions)

    report(answers, failed, time.perf_counter() - t0)

    # Second run: 40% simulated failure rate.
    print("\nSECTION 4: LIVE BUILD — STEP 5: FAILURE BATCH RUN")
    print("-" * 55)

    h.seed(7)
    t0 = time.perf_counter()

    answers, failed = await run_in_batches(
        questions,
        fail_rate=0.4,
    )

    report(answers, failed, time.perf_counter() - t0)

    # Save and analyse the successful answers from the failure batch.
    run_sqlite_demo(answers)

    print("failed:", [q.text[:40] for q in failed])




# ============================================================
# SECTION 5: SQLite
# ============================================================
def run_sqlite_demo(answers):
    # Create a temporary SQLite database in memory.
    # The database exists only while this connection remains open.
    con = sqlite3.connect(":memory:")

    # Create a table named 'answers'.
    # Each column has a name and a data type.
    con.execute(
        "CREATE TABLE answers ("
        "question TEXT, "       # Original question
        "answer TEXT, "         # Generated answer
        "cost_usd REAL, "       # LLM call cost
        "latency_s REAL, "      # Time taken to generate the answer
        "retries INTEGER)"      # Number of retry attempts
    )

    # Insert all successful answers into the table.
    # executemany() executes the same INSERT statement for every record.
    # The ? placeholders are populated with values from each Answer object.
    con.executemany(
        "INSERT INTO answers VALUES (?, ?, ?, ?, ?)",
        [
            (a.question, a.text, a.cost_usd, a.latency_s, a.retries)
            for a in answers
        ],
    )

    # Commit the insert operations to the database.
    con.commit()

    # Query the database to calculate three summary values:
    # COUNT(*)       = number of stored answers
    # SUM(cost_usd)  = total cost of all stored answers
    # SUM(retries>0) = number of answers that needed at least one retry
    #
    # fetchone() retrieves the single summary row returned by this query.
    n, total, retried = con.execute(
        "SELECT COUNT(*), SUM(cost_usd), SUM(retries > 0) "
        "FROM answers"
    ).fetchone()

    # Display the database summary.
    print(
        f"rows: {n} · total cost ${total:.6f} · "
        f"answers that needed a retry: {retried}"
    )

    # Retrieve only answers that needed retries.
    # ORDER BY retries DESC puts answers with the most retries first.
    for q, r in con.execute(
        "SELECT question, retries FROM answers "
        "WHERE retries > 0 ORDER BY retries DESC"
    ):
        # Display the retry count and the first 50 characters of the question.
        print(f"  retries={r}  {q[:50]}")

    # Close the database connection and release its resources.
    con.close()



# ============================================================
# SCRIPT EXECUTION
# ============================================================

if __name__ == "__main__":
    create_questions_csv()
    asyncio.run(run_gather_demo())
    asyncio.run(run_batching_demo())
    asyncio.run(run_retry_demo())
    run_live_build_logging_demo()
    asyncio.run(run_one_call_demo())
    asyncio.run(run_retry_live_demo())
    asyncio.run(run_batch_demos())