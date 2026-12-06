
"""The capstone's batch pipeline (Week 2).

Week 1's model call, made async, retried, batched, logged and stored.

From a notebook in notebooks/:     run_id, summary = await run()
From a terminal at the repo root:  python -m src.pipeline.pipeline
"""

import asyncio
import csv
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from openai import (
    APIConnectionError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from .logging_config import get_logger
from .models import Answer, Question, RunSummary
from .settings import ROOT, Settings
from .store import connect, save_run

# Create one validated settings object for the entire pipeline.
SETTINGS = Settings()

# Configure the pipeline's JSON logger.
log = get_logger(log_path=SETTINGS.log_path)

# These temporary failures may succeed if we try again later.
# Other errors, such as a missing API key or invalid request,
# are not retried because repeating them will not fix the problem.
RETRYABLE = (
    APIConnectionError,
    RateLimitError,
    InternalServerError,
)


@lru_cache(maxsize=1)
def get_client() -> AsyncOpenAI:
    """Create one reusable async OpenAI client on first use.

    SDK retries are disabled so our own retry logic can track
    and log every attempt.
    """
    return AsyncOpenAI(max_retries=0)


def cost_usd(tokens_in: int, tokens_out: int) -> float:
    """Calculate the API cost using the configured per-million-token prices."""
    return (
        tokens_in * SETTINGS.price_in_per_1m
        + tokens_out * SETTINGS.price_out_per_1m
    ) / 1_000_000


async def ask_llm(q: Question) -> Answer:
    """Send one question to the real model asynchronously.

    Measure the request latency, calculate its token cost,
    validate the result as an Answer, and log the call.
    """
    # Start measuring the duration of this model call.
    t0 = time.perf_counter()

    # Send the request to the configured OpenAI model.
    resp = await get_client().chat.completions.create(
        model=SETTINGS.model,
        temperature=SETTINGS.temperature,
        messages=[
            {"role": "system", "content": SETTINGS.system_prompt},
            {"role": "user", "content": q.text},
        ],
    )

    # Convert the model response into our validated Answer object.
    ans = Answer(
        question=q.text,
        text=resp.choices[0].message.content or "",
        cost_usd=cost_usd(
            resp.usage.prompt_tokens,
            resp.usage.completion_tokens,
        ),
        latency_s=time.perf_counter() - t0,
    )

    # Record the successful call in the JSON log.
    log.info(
        f"asked: {q.text[:40]} "
        f"({ans.latency_s:.2f}s, ${ans.cost_usd:.6f})"
    )

    return ans


async def ask_llm_with_retry(q: Question, tries: int | None = None) -> Answer:
    """Retry temporary API failures, waiting 1 s, then 2 s, etc.

    Only RETRYABLE errors are retried. Other errors are logged
    and raised immediately. Total latency includes retries and waits.
    """
    # Use the configured maximum attempts unless the caller overrides it.
    tries = tries or SETTINGS.max_tries

    # Measure total time, including failed attempts and waiting periods.
    t0 = time.perf_counter()

    for attempt in range(tries):
        try:
            # Attempt the actual model call.
            ans = await ask_llm(q)

        except RETRYABLE as exc:
            # If this was the last attempt, record the failure and raise it.
            if attempt == tries - 1:
                log.error(
                    f"gave up after {tries} tries: {q.text[:40]} ({exc!r})"
                )
                raise

            # Record the retry and wait using exponential backoff.
            log.warning(
                f"retry {attempt + 1} for: {q.text[:40]} ({exc!r})"
            )
            await asyncio.sleep(2 ** attempt)

        except Exception as exc:
            # Non-retryable errors are logged and raised immediately.
            log.error(f"not retried: {q.text[:40]} ({exc!r})")
            raise

        else:
            # The model call succeeded. Record the number of retries.
            ans.retries = attempt

            # Record the complete elapsed time, including previous failures.
            ans.latency_s = time.perf_counter() - t0

            return ans

    # Defensive fallback: normally the loop returns or raises.
    raise RuntimeError("unreachable")


async def run_in_batches(
    questions: list[Question],
    batch_size: int | None = None,
) -> tuple[list[Answer], list[Question]]:
    """Process questions in concurrent batches.

    Successful answers and permanently failed questions are returned
    separately, so one failed question does not stop the entire run.
    """
    # Use the configured batch size unless the caller supplies one.
    batch_size = batch_size or SETTINGS.batch_size

    answers: list[Answer] = []
    failed: list[Question] = []

    # Move through the question list one batch at a time.
    for i in range(0, len(questions), batch_size):
        chunk = questions[i : i + batch_size]

        # Log which batch is starting.
        log.info(f"batch {i // batch_size + 1}: {len(chunk)} questions")

        # Run all questions in this batch concurrently.
        # return_exceptions=True lets the other questions finish
        # even if one question fails all its retries.
        results = await asyncio.gather(
            *(ask_llm_with_retry(q) for q in chunk),
            return_exceptions=True,
        )

        # Match each result to its original question.
        for q, r in zip(chunk, results):
            if isinstance(r, BaseException):
                failed.append(q)
            else:
                answers.append(r)

        # Pause briefly before starting the next batch.
        await asyncio.sleep(0.1)

    return answers, failed



def load_questions(path: Path | None = None) -> list[Question]:
    """Read a CSV with a `text` column; skip blank rows.

    The default path comes from Settings. utf-8-sig also handles
    the invisible mark Excel may add to a UTF-8 CSV file.
    """
    # Use the configured CSV path unless the caller supplies another path.
    path = path or SETTINGS.questions_csv

    # Open the CSV with newline handling and Excel-compatible UTF-8 encoding.
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        # Ensure the CSV contains the column expected by the pipeline.
        if "text" not in (reader.fieldnames or []):
            raise ValueError(
                f"{path} needs a 'text' column; its header is {reader.fieldnames}"
            )

        # Convert non-empty CSV rows into validated Question objects.
        return [
            Question(text=row["text"].strip())
            for row in reader
            if (row.get("text") or "").strip()
        ]


def summarise_run(
    answers: list[Answer],
    n_questions: int,
    started_at: float,
    elapsed_s: float,
) -> RunSummary:
    """Roll the answers up into one run summary with performance metrics."""

    # Collect individual answer latencies for percentile calculations.
    latencies = [a.latency_s for a in answers]

    # Build the validated summary model from the run's results.
    return RunSummary(
        started_at=started_at,
        elapsed_s=elapsed_s,
        model=SETTINGS.model,
        n_questions=n_questions,
        n_failed=n_questions - len(answers),
        n_retries_total=sum(a.retries for a in answers),
        total_cost_usd=sum(a.cost_usd for a in answers),
        cost_per_query=float(np.mean([a.cost_usd for a in answers]))
        if answers else 0.0,
        latency_p50_s=float(np.percentile(latencies, 50))
        if answers else 0.0,
        latency_p95_s=float(np.percentile(latencies, 95))
        if answers else 0.0,
    )



async def run(
    questions: list[Question] | None = None,
) -> tuple[int, RunSummary]:
    """Load, answer, summarise and store a pipeline run.

    Returns the run ID in data/answers.db and its summary.
    """

    # Load questions from CSV unless a list was supplied by the caller.
    questions = load_questions() if questions is None else questions

    # Log the run size and the settings used for reproducibility.
    log.info(
        f"run start: {len(questions)} questions, "
        f"settings {SETTINGS.model_dump(mode='json')}"
    )

    # Capture wall-clock time and high-resolution elapsed-time start.
    started_at, t0 = time.time(), time.perf_counter()

    # Process all questions using the existing batch and retry logic.
    answers, failed = await run_in_batches(questions)

    # Avoid saving a misleading summary if every question failed.
    if questions and not answers:
        raise RuntimeError(
            f"all {len(questions)} questions failed, so no run was saved; "
            f"the reason is in {SETTINGS.log_path.relative_to(ROOT)}"
        )

    # Calculate cost, failure, retry and latency metrics.
    summary = summarise_run(
        answers,
        len(questions),
        started_at,
        time.perf_counter() - t0,
    )

    # Open the configured SQLite database.
    con = connect(SETTINGS.db_path)

    try:
        # Save the run summary and all successful answers.
        run_id = save_run(con, summary, answers)
    finally:
        # Always close the database connection.
        con.close()

    # Record the saved run in the application log.
    log.info(f"run {run_id} saved: {summary.model_dump_json()}")

    return run_id, summary


def main() -> None:
    """Terminal entry point for running the complete pipeline."""

    # Start the asynchronous pipeline from the normal Python entry point.
    run_id, s = asyncio.run(run())

    # Print the execution summary.
    print(
        f"run {run_id}: {s.n_questions - s.n_failed}/{s.n_questions} "
        f"answered, {s.n_failed} failed, {s.n_retries_total} retries, "
        f"{s.elapsed_s:.2f}s"
    )

    print(
        f"cost/query ${s.cost_per_query:.6f} · "
        f"latency p50 {s.latency_p50_s:.2f}s · "
        f"p95 {s.latency_p95_s:.2f}s"
    )

    print(f"saved to {SETTINGS.db_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
