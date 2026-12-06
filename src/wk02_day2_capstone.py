"""
Week 2 Day 2 - Section 6: Capstone Real Run.

Follows the instructor's notebook Section 6:
    6a - Verify the questions CSV.
    6b - Check retry behaviour without API calls.
    6c - Execute the real pipeline.
    6d - Query the SQLite database.

The actual pipeline and database logic remain in:
    src/pipeline/pipeline.py
    src/pipeline/store.py

The instructor's fake model helper remains in:
    notebook/wk02_helpers.py
"""

import asyncio
import csv
import sqlite3
import sys
from pathlib import Path

# ------------------------------------------------------------
# SECTION 0: PROJECT PATHS AND IMPORTS
# ------------------------------------------------------------

# Locate the project root (one level above the src directory).
ROOT = Path(__file__).resolve().parents[1]

# Locate the instructor's helper directory.
HELPER_DIR = ROOT / "notebook"

# Add the helper directory so Python can import wk02_helpers.py.
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))

# Import the instructor's fake model helper.
import wk02_helpers as h

# Import the actual capstone pipeline and its data models.
from pipeline import pipeline as pl
from pipeline.models import Question as CapQuestion
from pipeline.models import Answer as CapAnswer
from pipeline.settings import Settings


SETTINGS = Settings()


# ------------------------------------------------------------
# SECTION 6a: YOUR QUESTIONS
# ------------------------------------------------------------

def verify_questions_csv() -> None:
    """Verify that the questions CSV exists and contains questions."""

    # Use the same questions CSV configured for the pipeline.
    qfile = SETTINGS.questions_csv

    if not qfile.exists():
        raise FileNotFoundError(
            f"Questions CSV not found: {qfile}"
        )

    # Read the existing CSV without overwriting it.
    with open(qfile, newline="", encoding="utf-8-sig") as f:
        questions = list(csv.DictReader(f))

    # Display the number of available questions.
    print("already there, not overwritten:", qfile)
    print(len(questions), "questions")

    if not questions:
        raise ValueError("The questions CSV contains no questions.")


# ------------------------------------------------------------
# SECTION 6b: CHECK RETRY WITHOUT SPENDING ANYTHING
# ------------------------------------------------------------

async def verify_retry_behaviour() -> None:
    """
    Temporarily replace ask_llm with the instructor's stand-in.

    Test 1: Fails twice, then answers.
    Test 2: Never answers; the batch records the failure.
    Finally: Restore the original real ask_llm function.
    """

    def stand_in(fails):
        """Create a fake ask_llm function using the instructor helper."""

        flaky = h.make_flaky(fails)

        async def ask(q):
            # Call the fake model. It fails the requested number of times.
            r = await flaky(q.text)

            # Convert the fake reply into the pipeline's Answer model.
            return CapAnswer(
                question=q.text,
                text=r.text,
                cost_usd=0.0,
                latency_s=0.1,
            )

        return ask

    # Preserve the actual model function before replacing it.
    real_ask_llm = pl.ask_llm

    try:
        # Test 1: Two failures followed by a successful answer.
        pl.ask_llm = stand_in(2)

        answer = await pl.ask_llm_with_retry(
            CapQuestion(text="What is RAG?")
        )

        print(
            "fails twice, then answers :",
            "retries =",
            answer.retries,
        )

        # Test 2: The fake model never succeeds.
        pl.ask_llm = stand_in(99)

        answers_, failed_ = await pl.run_in_batches(
            [CapQuestion(text="What is RAG?")]
        )

        print(
            "never answers             :",
            len(answers_),
            "answered,",
            len(failed_),
            "failed, run carried on",
        )

    finally:
        # Always restore the real model function, even if a test fails.
        pl.ask_llm = real_ask_llm

    print(
        "real ask_llm restored     :",
        pl.ask_llm is real_ask_llm,
    )


# ------------------------------------------------------------
# SECTION 6c: THE REAL RUN
# ------------------------------------------------------------

async def execute_real_run():
    """
    Run all questions through the real OpenAI model.

    The pipeline handles batching, retries, metrics and SQLite storage.
    """

    run_id, summary = await pl.run()

    print(
        f"run {run_id}: "
        f"{summary.n_questions - summary.n_failed}/{summary.n_questions} "
        f"answered · {summary.n_failed} failed · "
        f"{summary.n_retries_total} retries · "
        f"{summary.elapsed_s:.1f} s"
    )

    print(
        f"cost/query ${summary.cost_per_query:.6f} · "
        f"latency p50 {summary.latency_p50_s:.2f} s · "
        f"p95 {summary.latency_p95_s:.2f} s"
    )

    return run_id


# ------------------------------------------------------------
# SECTION 6d: ASK THE DATABASE
# ------------------------------------------------------------

def inspect_database(run_id: int) -> None:
    """Display recent runs and sample answers from the current run."""

    db_path = SETTINGS.db_path

    # Open the SQLite database created by the pipeline.
    con = sqlite3.connect(db_path)

    try:
        print("\nruns (newest first):")

        # Display the three most recent pipeline runs.
        for row in con.execute(
            """
            SELECT
                id,
                n_questions,
                n_failed,
                n_retries_total,
                ROUND(cost_per_query, 6),
                ROUND(latency_p95_s, 2)
            FROM runs
            ORDER BY id DESC
            LIMIT 3
            """
        ):
            print(
                "  id, questions, failed, retries, cost/query, p95 =",
                row,
            )

        print(f"\nanswers in run {run_id}:")

        # Display the first three question-and-answer records.
        for question, answer in con.execute(
            """
            SELECT question, answer
            FROM answers
            WHERE run_id = ?
            LIMIT 3
            """,
            (run_id,),
        ):
            print(f"  {question[:45]}\n    → {answer[:90]}")

    finally:
        # Always close the database connection.
        con.close()


# ------------------------------------------------------------
# MAIN: RUN SECTION 6 IN INSTRUCTOR'S ORDER
# ------------------------------------------------------------

async def main() -> None:
    print("\nWEEK 2 DAY 2 - SECTION 6: CAPSTONE")
    print("=" * 55)

    # Section 6a: Verify the question corpus.
    print("\nSECTION 6a: YOUR QUESTIONS")
    print("-" * 55)
    verify_questions_csv()

    # Section 6b: Test retry logic without spending API credits.
    print("\nSECTION 6b: RETRY VERIFICATION")
    print("-" * 55)
    await verify_retry_behaviour()

    # Section 6c: Execute the real model pipeline.
    print("\nSECTION 6c: REAL PIPELINE RUN")
    print("-" * 55)
    run_id = await execute_real_run()

    # Section 6d: Query the persisted results.
    print("\nSECTION 6d: DATABASE RESULTS")
    print("-" * 55)
    inspect_database(run_id)

    print("\n" + "=" * 55)
    print("WEEK 2 DAY 2 CAPSTONE SECTION 6 COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    asyncio.run(main())
