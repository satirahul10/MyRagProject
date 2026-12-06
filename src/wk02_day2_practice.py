"""
Week 2 Day 2 - Practice Assignment

Part A: asyncio.as_completed
    Process answers in the order they finish.

Part B: asyncio.Semaphore
    Limit the number of concurrent calls.

Part C: Stretch exercise
    Compare real pipeline batch sizes.
    This is disabled by default because it makes real API calls.

Parts A and B reuse the fake model and retry implementation from
src/wk02_day2.py. They do not make real OpenAI API calls.
"""

import asyncio
import logging
import time

# Reuse the instructor's fake-model implementation and helper functions.
from wk02_day2 import (
    Question,
    ask_llm_with_retry,
    h,
    log,
)


# ============================================================
# PART A - asyncio.as_completed
# ============================================================

async def run_stream(texts, fail_rate=0.0):
    """
    Run multiple questions concurrently and print each answer
    as soon as that answer finishes.

    Unlike asyncio.gather(), as_completed() allows us to process
    results in completion order rather than input order.
    """

    # Record the starting time so we can display elapsed time.
    t0 = time.perf_counter()

    # Create one retry-enabled task for each question.
    tasks = [
        ask_llm_with_retry(
            Question(text=text),
            fail_rate=fail_rate,
        )
        for text in texts
    ]

    # Iterate over tasks in the order they complete.
    for next_done in asyncio.as_completed(tasks):
        try:
            # Wait for the next completed task.
            answer = await next_done

            # Print the answer's completion time, retry count and question.
            print(
                f"  {time.perf_counter() - t0:4.1f}s  "
                f"retries={answer.retries}  "
                f"{answer.question[:45]}"
            )

        except Exception:
            # A question that fails all retry attempts is reported,
            # but it does not stop the remaining results from being processed.
            print(
                f"  {time.perf_counter() - t0:4.1f}s  failed"
            )


async def run_part_a():
    """
    Execute Part A twice:
    1. Without simulated failures.
    2. With a 40% simulated failure rate.
    """

    print("\n" + "=" * 60)
    print("PART A - asyncio.as_completed")
    print("=" * 60)

    # Keep the output readable by showing only errors from the logger.
    log.setLevel(logging.ERROR)

    try:
        for rate in (0.0, 0.4):
            print(f"\nfail_rate={rate}")

            # Reset the fake model's random sequence so the failures
            # are reproducible between executions.
            h.seed(3)

            # Use the first six instructor demo questions.
            await run_stream(
                h.DEMO_QUESTIONS[:6],
                fail_rate=rate,
            )

    finally:
        # Restore the normal logging level even if the exercise fails.
        log.setLevel(logging.INFO)


# ============================================================
# PART B - asyncio.Semaphore
# ============================================================

async def run_part_b():
    """
    Run nine fake model calls with a maximum concurrency of three.

    A semaphore controls how many calls may enter the protected
    section at the same time.
    """

    print("\n" + "=" * 60)
    print("PART B - asyncio.Semaphore")
    print("=" * 60)

    # Allow at most three calls to run concurrently.
    sem = asyncio.Semaphore(3)

    async def capped(question):
        """
        Run one fake model call while holding a semaphore slot.

        If three calls are already running, this coroutine waits
        until one of them releases its slot.
        """

        async with sem:
            return await h.fake_ask_llm(
                question,
                latency=0.5,
            )

    # Measure the total time for all nine calls.
    t0 = time.perf_counter()

    # Schedule all nine calls. The semaphore limits active calls to 3.
    await asyncio.gather(
        *(
            capped(question)
            for question in h.DEMO_QUESTIONS[:9]
        )
    )

    elapsed = time.perf_counter() - t0

    print(
        f"9 calls, 3 at a time: {elapsed:.1f} s"
    )


# ============================================================
# PART C - STRETCH EXERCISE
# ============================================================

# Keep this False unless you explicitly want to make real API calls.
RUN_PRACTICE_C = False


async def run_part_c():
    """
    Compare real pipeline batch sizes of 1, 5 and 10.

    This exercise uses the real OpenAI model through the capstone
    pipeline. It is disabled by default.

    The answers are not saved to the SQLite database by this exercise.
    """

    if not RUN_PRACTICE_C:
        print("\n" + "=" * 60)
        print("PART C - STRETCH EXERCISE")
        print("=" * 60)
        print("Skipped: RUN_PRACTICE_C is False.")
        print("Set it to True in the source file to run real API calls.")
        return

    from pipeline import pipeline as pl

    print("\n" + "=" * 60)
    print("PART C - REAL PIPELINE BATCH-SIZE COMPARISON")
    print("=" * 60)

    # Load the same questions used by the capstone.
    questions = pl.load_questions()

    # Compare the three batch sizes specified by the instructor.
    for batch_size in (1, 5, 10):
        t0 = time.perf_counter()

        answers, failed = await pl.run_in_batches(
            questions,
            batch_size=batch_size,
        )

        elapsed = time.perf_counter() - t0

        print(
            f"batch size {batch_size:>2}: "
            f"{len(answers)}/{len(questions)} answered "
            f"in {elapsed:5.1f} s"
        )

        if failed:
            print(f"  failed questions: {len(failed)}")


# ============================================================
# MAIN - RUN THE PRACTICE ASSIGNMENT
# ============================================================

async def main():
    """
    Run the practice assignment in instructor order:
    Part A, Part B, then optional Part C.
    """

    print("\n" + "=" * 60)
    print("WEEK 2 DAY 2 - PRACTICE ASSIGNMENT")
    print("=" * 60)

    await run_part_a()
    await run_part_b()
    await run_part_c()

    print("\n" + "=" * 60)
    print("WEEK 2 DAY 2 - PRACTICE EXECUTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    # Start the async event loop once when running this Python script.
    asyncio.run(main())
