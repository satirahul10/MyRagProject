"""The pipeline's store: one row per run, one row per answer,
in data/answers.db.
"""

import sqlite3
import time
from pathlib import Path

from .models import Answer, RunSummary


# Create both tables if they do not already exist.
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at       REAL    NOT NULL,
    elapsed_s        REAL    NOT NULL,
    model            TEXT    NOT NULL,
    n_questions      INTEGER NOT NULL,
    n_failed         INTEGER NOT NULL,
    n_retries_total  INTEGER NOT NULL,
    total_cost_usd   REAL    NOT NULL,
    cost_per_query   REAL    NOT NULL,
    latency_p50_s    REAL    NOT NULL,
    latency_p95_s    REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS answers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    question    TEXT    NOT NULL,
    answer      TEXT    NOT NULL,
    cost_usd    REAL    NOT NULL,
    latency_s   REAL    NOT NULL,
    retries     INTEGER NOT NULL,
    created_at  REAL    NOT NULL
);
"""


def connect(path: Path) -> sqlite3.Connection:
    """Open the database, creating the file and tables if needed."""

    # Ensure the database's parent directory exists.
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # Open or create the SQLite database.
    con = sqlite3.connect(path)

    # Enforce the relationship between answers and existing runs.
    con.execute("PRAGMA foreign_keys = ON")

    # Create the tables if this is the first connection.
    con.executescript(SCHEMA)

    return con


def save_run(
    con: sqlite3.Connection,
    summary: RunSummary,
    answers: list[Answer],
) -> int:
    """Insert the run and its answers in one transaction.
    Returns the new run's ID.
    """

    # The transaction commits everything together or rolls back on error.
    with con:
        cur = con.execute(
            "INSERT INTO runs (started_at, elapsed_s, model, n_questions, "
            "n_failed, n_retries_total, total_cost_usd, cost_per_query, "
            "latency_p50_s, latency_p95_s) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                summary.started_at,
                summary.elapsed_s,
                summary.model,
                summary.n_questions,
                summary.n_failed,
                summary.n_retries_total,
                summary.total_cost_usd,
                summary.cost_per_query,
                summary.latency_p50_s,
                summary.latency_p95_s,
            ),
        )

        # Capture the ID generated for this run.
        run_id = cur.lastrowid

        # Use one timestamp for all answers in this run.
        now = time.time()

        # Insert all successful answers associated with this run.
        con.executemany(
            "INSERT INTO answers "
            "(run_id, question, answer, cost_usd, latency_s, retries, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    a.question,
                    a.text,
                    a.cost_usd,
                    a.latency_s,
                    a.retries,
                    now,
                )
                for a in answers
            ],
        )

    return run_id
