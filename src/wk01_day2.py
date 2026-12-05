"""
Week 1 - Day 2: Measure, Decide, Document
-----------------------------------------
A class-based Python version of wk01_day2_measure_and_decide.ipynb.
Run independently:
    py wk01_day2.py
Use the learning capstone's Day 1 client:
    Set RUN_CAPSTONE = True below.
    Place this file in your repo's notebooks/ folder.
Dependencies for standalone mode:
    py -m pip install openai python-dotenv

The standalone examples use OpenAI chat completions, an in-memory SQLite
database, Python arithmetic, the system clock, and a Markdown ADR template.
"""

from __future__ import annotations

import os
import re
import sqlite3
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# 0. Configuration
# ---------------------------------------------------------------------------

RUN_CAPSTONE = True

MODEL_NAME = "gpt-4o-mini"
SYSTEM_PROMPT = "You are concise."

# USD per 1 million tokens. These are the illustrative values in the
# original Day 2 notebook; verify current pricing before using them.
PRICE_INPUT_PER_MILLION = 0.15
PRICE_OUTPUT_PER_MILLION = 0.60

QUESTIONS = [
    "What is RAG in one sentence?",
    "Why might an LLM hallucinate?",
    "What does an API key protect?",
    "Name one risk of putting company documents into a chatbot.",
    "What is a system prompt?",
]


# ---------------------------------------------------------------------------
# 1. LLMClient: one place to communicate with the language model
# ---------------------------------------------------------------------------

class LLMClient:
    """
    Wraps the model API.
    Attributes:
        model: The model name used for API calls.
        system_prompt: The default instruction sent with each question.
        client: The OpenAI client object.
        source_description: Explains where the client came from.
    """
    def __init__(
        self,
        client: Any,
        model: str,
        system_prompt: str = SYSTEM_PROMPT,
        source_description: str = "standalone Day 2 client",
    ) -> None:
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.source_description = source_description

    def call(
        self,
        question: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> Any:
        """
        Send a question and return the complete API response object.
        `call()` returns the full response, including token usage and message
        metadata. This is useful when measuring cost and performance.
        """
        selected_system_prompt = system or self.system_prompt

        # In capstone mode, the wrapped object is Day1ClientAdapter and
        # already knows how to call src.hello_llm.call().
        if hasattr(self.client, "call"):
            return self.client.call(
                question,
                system=selected_system_prompt,
                temperature=temperature,
            )

        # In standalone mode, self.client is the official OpenAI client.
        return self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": selected_system_prompt},
                {"role": "user", "content": question},
            ],
        )

    def ask(
        self,
        question: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        """
        Return only the answer text.
        `ask()` uses `call()` internally, then extracts the generated text.
        """
        if hasattr(self.client, "ask"):
            selected_system_prompt = system or self.system_prompt
            return self.client.ask(
                question,
                system=selected_system_prompt,
                temperature=temperature,
            )

        response = self.call(question, system, temperature)
        return response.choices[0].message.content or ""


def build_llm_client() -> LLMClient:
    """Create the correct LLMClient for standalone or capstone mode."""
    if RUN_CAPSTONE:
        # This script is expected to live in the repo's notebooks/ folder.
        repository_root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repository_root))

        try:
            from src.hello_llm import ask, call, MODEL  # type: ignore
        except ModuleNotFoundError as error:
            if error.name not in ("src", "src.hello_llm"):
                raise
            raise RuntimeError(
                f"Could not import src/hello_llm.py from {repository_root}. "
                "Put this file in the notebooks/ folder, finish Day 1 Lab "
                "Step 2, or set RUN_CAPSTONE = False."
            ) from error

        # Adapter: retain the Day 1 functions while giving Day 2 one object
        # with .ask() and .call() methods.
        class Day1ClientAdapter:
            def call(
                self,
                question: str,
                system: str | None = None,
                temperature: float = 0.0,
            ) -> Any:
                # Day 1's call signature may not expose every optional
                # parameter. Use the supported arguments deliberately.
                if system is None and temperature == 0.0:
                    return call(question)
                return call(question, system=system, temperature=temperature)

            def ask(
                self,
                question: str,
                system: str | None = None,
                temperature: float = 0.0,
            ) -> str:
                if system is None and temperature == 0.0:
                    return ask(question)
                return ask(question, system=system, temperature=temperature)

        adapter = Day1ClientAdapter()
        return LLMClient(
            client=adapter,
            model=MODEL,
            source_description="your src/hello_llm.py (Day 1 capstone)",
        )

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    openai_client = OpenAI()

    return LLMClient(
        client=openai_client,
        model=MODEL_NAME,
        system_prompt=SYSTEM_PROMPT,
        source_description="this file's standalone OpenAI client",
    )


# ---------------------------------------------------------------------------
# 2. Data model and measurement classes
# ---------------------------------------------------------------------------

@dataclass
class MeasurementResult:
    """
    Stores the measurements for one model request.
    A dataclass automatically creates an initializer and useful
    representation methods for the attributes declared here.
    """

    question: str
    elapsed_seconds: float
    input_tokens: int
    output_tokens: int
    cost_usd: float


class PerformanceMeasurement:
    """Runs a set of questions and records cost and latency."""

    def __init__(
        self,
        llm: LLMClient,
        input_price_per_million: float,
        output_price_per_million: float,
    ) -> None:
        self.llm = llm
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self.results: list[MeasurementResult] = []

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate one request's estimated cost in US dollars."""
        input_cost = (
            input_tokens * self.input_price_per_million / 1_000_000
        )
        output_cost = (
            output_tokens * self.output_price_per_million / 1_000_000
        )
        return input_cost + output_cost

    def measure_one(self, question: str) -> MeasurementResult:
        """Call the model once and measure elapsed time and token cost."""
        start_time = time.perf_counter()
        response = self.llm.call(question)
        elapsed_seconds = time.perf_counter() - start_time

        usage = response.usage
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens

        result = MeasurementResult(
            question=question,
            elapsed_seconds=elapsed_seconds,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=self.calculate_cost(input_tokens, output_tokens),
        )
        self.results.append(result)
        return result

    def measure_many(self, questions: list[str]) -> list[MeasurementResult]:
        """Measure each question once and return all measurement records."""
        self.results = []

        for question in questions:
            result = self.measure_one(question)
            print(
                f"{result.elapsed_seconds:5.2f} s   "
                f"${result.cost_usd:.6f}   "
                f"{result.input_tokens:>3} in / "
                f"{result.output_tokens:>3} out   "
                f"{result.question}"
            )

        return self.results

    @staticmethod
    def percentile(values: list[float], percentile_value: float) -> float:
        """
        Calculate a linearly interpolated percentile.

        This follows the same general percentile approach used by
        numpy.percentile for the 50th and 95th percentiles.
        """
        if not values:
            raise ValueError("Cannot calculate a percentile from no values.")

        ordered_values = sorted(values)
        position = (len(ordered_values) - 1) * percentile_value / 100
        lower_index = int(position)
        upper_index = min(lower_index + 1, len(ordered_values) - 1)
        fraction = position - lower_index

        return (
            ordered_values[lower_index] * (1 - fraction)
            + ordered_values[upper_index] * fraction
        )

    def summary(self) -> dict[str, float]:
        """Calculate mean cost and p50/p95 latency for measured calls."""
        if not self.results:
            raise ValueError("Run measure_many() before requesting a summary.")

        costs = [result.cost_usd for result in self.results]
        latencies = [result.elapsed_seconds for result in self.results]

        return {
            "cost_per_query": statistics.mean(costs),
            "latency_p50": self.percentile(latencies, 50),
            "latency_p95": self.percentile(latencies, 95),
        }


class KPIReport:
    """Prints the eight programme KPIs and marks those measured today."""

    def __init__(self, measurements: dict[str, float]) -> None:
        self.measurements = measurements

    def display(self) -> None:
        cost = self.measurements["cost_per_query"]
        p50 = self.measurements["latency_p50"]
        p95 = self.measurements["latency_p95"]

        scoreboard = [
            ("Task success rate", "—", "needs graded answers to known questions"),
            ("Grounded response rate", "—", "needs the documents used to answer"),
            ("Retrieval hit rate", "—", "needs retrieval: finding the right document"),
            ("Cost / query", f"${cost:.6f}", "measured: tokens × price, mean of calls"),
            ("Latency p50 / p95", f"{p50:.2f}s / {p95:.2f}s", "measured: wall-clock time per call"),
            ("Tool / function success", "—", "needs tools the system can call"),
            ("Escalation rate", "—", "needs a path to hand a question to a person"),
            ("Stakeholder NPS", "—", "needs real users to ask"),
        ]

        print("\nEIGHT-KPI SCOREBOARD")
        for name, value, explanation in scoreboard:
            print(f"{name:<24}{value:<18}{explanation}")


# ---------------------------------------------------------------------------
# 3. Exact tools versus an LLM
# ---------------------------------------------------------------------------

class OrderRepository:
    """
    A tiny database repository using SQLite in memory.
    The repository owns database setup and the query used to find an order.
    Nothing is persisted to a database file.
    """

    def __init__(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self._create_table()
        self._insert_sample_orders()

    def _create_table(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                status TEXT NOT NULL
            )
            """
        )

    def _insert_sample_orders(self) -> None:
        sample_orders = [
            ("A-1041", "delivered"),
            ("A-1042", "shipped"),
            ("A-1043", "cancelled"),
        ]
        self.connection.executemany(
            "INSERT INTO orders (order_id, status) VALUES (?, ?)",
            sample_orders,
        )
        self.connection.commit()

    def get_status(self, order_id: str) -> str | None:
        """Return the stored status, or None if the order does not exist."""
        row = self.connection.execute(
            "SELECT status FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()

        return row[0] if row else None

    def close(self) -> None:
        """Close the in-memory database connection."""
        self.connection.close()


class DecisionDemonstrator:
    """Compares exact tools with model answers for three kinds of questions."""

    def __init__(self, llm: LLMClient, orders: OrderRepository) -> None:
        self.llm = llm
        self.orders = orders

    def compare_order_status(self) -> None:
        print("\n1. ORDER STATUS: DATABASE VS MODEL")

        start_time = time.perf_counter()
        status = self.orders.get_status("A-1042")
        database_ms = (time.perf_counter() - start_time) * 1000
        print(f"database : {status}   ({database_ms:.2f} ms, $0)")

        start_time = time.perf_counter()
        model_answer = self.llm.ask(
            "What is the status of order A-1042?"
        )
        model_seconds = time.perf_counter() - start_time
        print(f"model    : {model_answer}   ({model_seconds:.2f} s)")

    def compare_tax_calculation(self) -> None:
        print("\n2. TAX CALCULATION: PYTHON VS MODEL")

        income = 1_234_567
        threshold = 250_000
        rate = 0.185
        cess = 0.04

        tax = (income - threshold) * rate * (1 + cess)
        print(f"python : {tax:,.2f}")

        model_answer = self.llm.ask(
            f"An income of {income:,} is taxed at {rate:.1%} "
            f"on the amount above {threshold:,}, plus a {cess:.0%} "
            "cess on that tax. What is the total tax? "
            "Reply with the number only."
        )
        print("model  :", model_answer)

    def compare_current_date(self) -> None:
        print("\n3. CURRENT DATE: SYSTEM CLOCK VS MODEL")

        print("clock :", date.today().isoformat())
        print("model :", self.llm.ask(
            "What is today's date? Reply with the date only."
        ))

    def run_all(self) -> None:
        self.compare_order_status()
        self.compare_tax_calculation()
        self.compare_current_date()


# ---------------------------------------------------------------------------
# 4. ADR document class: create a safe-to-fill template
# ---------------------------------------------------------------------------

class ADRDocument:
    """
    Represents the Architecture Decision Record template.
    The class keeps the template text and file-writing behavior together.
    It never overwrites an existing ADR.
    """

    TEMPLATE = """# ADR-0001: Capstone Framing — <Your Capstone Name>

- **Status:** Draft v1
- **Date:** <YYYY-MM-DD>
- **Author:** <your name>

## Context

<2–3 sentences: what problem this capstone solves, for whom, and why it matters to them.>

## Corpus

<one sentence: which documents (5–20, no real personal or confidential data) and where they come from.>

## Decision — Solution Framing Canvas

| Field | Your answer (one sentence each) |
|---|---|
| **Inputs** | <what the user sends: a question in plain language, a file, parameters> |
| **Tools** | <what the system can call: the LLM, later a retriever or a database> |
| **Memory** | <what it remembers between questions: nothing, this conversation, or more> |
| **Outputs** | <what it returns: an answer, its sources, a structured result> |
| **Autonomy level** | <where it sits on the spectrum (chatbot, Q&A app, workflow, agentic system) and why> |
| **Decision boundaries** | <what it may do on its own, and what it must refuse or hand to a person> |
| **Success metrics** | <which of the eight KPIs matter most for this capstone, and why> |

## Consequences

- **Positive:** <2–3 bullets: what this design makes possible>
- **Negative / risks:** <2–3 bullets: what is harder, costlier or riskier because of it>
- **To revisit:** <1–2 bullets: decisions you expect to change once the system has more parts>
"""

    PLACEHOLDER_PATTERN = r"<[^\s<>](?:[^<>\n]*[^<>\s-])?>"

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path

    def count_placeholders(self, content: str | None = None) -> int:
        """Count fill-in placeholders in the template or supplied content."""
        text_to_check = content if content is not None else self.TEMPLATE
        return len(re.findall(self.PLACEHOLDER_PATTERN, text_to_check))

    def create_if_missing(self) -> None:
        """Create the ADR file only when it does not already exist."""
        if self.output_path.exists():
            print("already there, not overwritten:", self.output_path)
        else:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_text(self.TEMPLATE, encoding="utf-8")
            print("wrote", self.output_path)

        saved_content = self.output_path.read_text(encoding="utf-8")
        print(
            self.count_placeholders(saved_content),
            "placeholders left to fill (Lab Step 3)",
        )

    def preview(self) -> None:
        """Count placeholders without creating or changing a file."""
        print(
            "RUN_CAPSTONE is False: nothing written. The template has",
            self.count_placeholders(),
            "placeholders.",
        )


# ---------------------------------------------------------------------------
# 5. Application class: coordinates the sections in the correct order
# ---------------------------------------------------------------------------

class DayTwoLesson:
    """Runs the Day 2 lesson from setup through documentation."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def show_setup(self) -> None:
        print("OpenAI key :", "set ✓" if os.environ.get("OPENAI_API_KEY") else "MISSING ✗")
        print("Model      :", self.llm.model)
        print("Using      :", self.llm.source_description)

    def run_measure_section(self) -> None:
        print("\n" + "=" * 72)
        print("SECTION 1: MEASURE")
        print("=" * 72)

        measurement = PerformanceMeasurement(
            llm=self.llm,
            input_price_per_million=PRICE_INPUT_PER_MILLION,
            output_price_per_million=PRICE_OUTPUT_PER_MILLION,
        )
        measurement.measure_many(QUESTIONS)
        KPIReport(measurement.summary()).display()

    def run_decide_section(self) -> None:
        print("\n" + "=" * 72)
        print("SECTION 2: DECIDE")
        print("=" * 72)

        order_repository = OrderRepository()
        try:
            demonstrator = DecisionDemonstrator(self.llm, order_repository)
            demonstrator.run_all()
        finally:
            order_repository.close()

        print(
            "\nRULE: If cost, latency, regulation, determinism or freshness "
            "disqualifies AI, choose the appropriate conventional tool."
        )

    def run_document_section(self) -> None:
        print("\n" + "=" * 72)
        print("SECTION 3: DOCUMENT")
        print("=" * 72)

        repository_root = Path(__file__).resolve().parent.parent
        adr_path = repository_root / "docs" / "adr" / "0001-capstone-framing.md"
        adr = ADRDocument(adr_path)

        if RUN_CAPSTONE:
            adr.create_if_missing()
        else:
            adr.preview()

    def run(self) -> None:
        self.show_setup()
        self.run_measure_section()
        self.run_decide_section()
        self.run_document_section()

        print("\n" + "=" * 72)
        print("DAY 2 COMPLETE")
        print("=" * 72)
        print("1. Measured cost per query and latency p50/p95.")
        print("2. Compared an LLM with a database, Python arithmetic and the clock.")
        print("3. Prepared the Solution Framing Canvas / ADR template.")


def main() -> None:
    """Program entry point."""
    if not RUN_CAPSTONE:
        from dotenv import load_dotenv
        load_dotenv()

    llm = build_llm_client()
    lesson = DayTwoLesson(llm)
    lesson.run()


if __name__ == "__main__":
    main()
