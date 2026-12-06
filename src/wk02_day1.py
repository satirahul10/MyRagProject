
"""Week 2 Day 1 - Typed Contracts and Async Basics.

Implementation follows the instructor's notebook.
"""


# ============================================================
# SECTION 0: SETUP
# ============================================================

"""Week 2 Day 1 - Section 0: Environment verification."""
import asyncio
import os
import sys
import time
from pathlib import Path
from openai import AsyncOpenAI

from dotenv import load_dotenv

# Locate the project root.
ROOT = Path(__file__).resolve().parents[1]

# Load environment variables from the project root.
load_dotenv()

print("WEEK 2 - DAY 1: SETUP VERIFICATION")
print("-" * 40)

# 1. Python version
print(
    "Python     :",
    sys.version.split()[0],
    "✓" if sys.version_info >= (3, 10) else "✗"
)

# 2. OpenAI API key availability
print(
    "OpenAI key :",
    "set ✓" if os.environ.get("OPENAI_API_KEY") else "MISSING"
)

# 3. Instructor helper
helper_path = ROOT / "notebook" / "wk02_helpers.py"
print(
    "Helper     :",
    "wk02_helpers ✓" if helper_path.exists() else "MISSING"
)
print("-" * 40)

MODEL = "gpt-4o-mini"
PRICE_IN, PRICE_OUT = 0.15, 0.60


HELPER_DIR = ROOT / "notebook"

if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))

import wk02_helpers as h



# ============================================================
# SECTION 1: A BASIC PYDANTIC MODEL
# ============================================================

from typing import Optional
from pydantic import BaseModel, ValidationError

class User(BaseModel):
    name: str
    age: int
    email: Optional[str] = None


print("\nSECTION 1: A BASIC PYDANTIC MODEL")
print("-" * 40)

u = User(name="Asha", age=29)

print("u              :", u)
print("u.model_dump() :", u.model_dump())

u2 = User(name="Bo", age="30")

print("age='30'       :", u2.age, type(u2.age).__name__)


# ============================================================
# SECTION 2: WHEN BAD DATA GOES IN
# ============================================================

print("\nSECTION 2: WHEN BAD DATA GOES IN")
print("-" * 40)

try:
    User(name="Asha", age="not a number")

except ValidationError as exc:
    for e in exc.errors():
        print("which field :", e["loc"][0])
        print("which rule  :", e["type"], "-", e["msg"])
        print("what you sent:", repr(e["input"]))



# ============================================================
# SECTION 3: PARSING A MODEL'S JSON
# ============================================================

class ExpectedAnswer(BaseModel):
    summary: str
    confidence: float
    sources: list[str]


print("\nSECTION 3: PARSING A MODEL'S JSON")
print("-" * 40)

replies = {
    "A well-formed ": '{"summary": "RAG grounds answers in retrieved text.", "confidence": 0.9, "sources": ["doc1"]}',
    "B wrong type  ": '{"summary": "RAG grounds answers in retrieved text.", "confidence": "high", "sources": ["doc1"]}',
    "C missing     ": '{"summary": "RAG grounds answers in retrieved text.", "confidence": 0.9}',
}

for name, raw in replies.items():
    try:
        parsed = ExpectedAnswer.model_validate_json(raw)
        print(f"{name}: ok · confidence={parsed.confidence} · sources={parsed.sources}")

    except ValidationError as exc:
        e = exc.errors()[0]
        print(f"{name}: {e['loc'][0]} · {e['type']} · input={e['input']!r}")



# --------------------------------------------------
# SECTION 3: REAL OPENAI API CALL
# --------------------------------------------------

print("\nREAL OPENAI API CALL")
print("----------------------------------------")

from openai import OpenAI
client = OpenAI()

resp = client.chat.completions.create(
    model=MODEL,
    temperature=0,
    response_format={"type": "json_object"},
    messages=[
        {
            "role": "system",
            "content": (
                'Reply in JSON with keys "summary" (string), '
                '"confidence" (number 0-1) and '
                '"sources" (list of strings, empty if none).'
            ),
        },
        {
            "role": "user",
            "content": "What is retrieval-augmented generation?",
        },
    ],
)

raw = resp.choices[0].message.content

try:
    print(ExpectedAnswer.model_validate_json(raw))
except ValidationError as exc:
    print(
        "rejected:",
        [(e["loc"], e["type"]) for e in exc.errors()],
    )


# --------------------------------------------------
# SECTION 4: SYNC VS ASYNC, TIMED
# --------------------------------------------------
async def section4_sync_vs_async():
    print("\nSECTION 4: SYNC VS ASYNC, TIMED")
    print("----------------------------------------")

    questions = h.DEMO_QUESTIONS[:10]

    # Synchronous execution
    t0 = time.perf_counter()
    for q in questions:
        h.fake_ask_llm_sync(q, latency=0.5)

    sync_s = time.perf_counter() - t0

    # Asynchronous execution
    t0 = time.perf_counter()
    await asyncio.gather(
        *(h.fake_ask_llm(q, latency=0.5) for q in questions)
    )

    async_s = time.perf_counter() - t0

    print(f"sync  : {sync_s:.2f} s for {len(questions)} calls")
    print(f"async : {async_s:.2f} s for {len(questions)} calls")
    print(f"about {sync_s / async_s:.0f}× faster")



# --------------------------------------------------
# SECTION 5: THREE KEYWORDS AND AWAIT
# --------------------------------------------------

async def hello(name):
    await asyncio.sleep(0.1)
    return f"hi, {name}"


async def section5_async_keywords():

    print("\nSECTION 5: THREE KEYWORDS AND AWAIT")
    print("----------------------------------------")

    c = hello("Asha")

    print("calling it  :", type(c).__name__)
    print("awaiting it :", await c)

    c2 = hello("Bo")

    try:
        asyncio.run(c2)

    except RuntimeError as exc:
        c2.close()
        print("asyncio.run :", exc)


# --------------------------------------------------
# SECTION 6: REAL CALLS IN PARALLEL
# --------------------------------------------------

async def section6_real_calls_parallel():

    print("\nSECTION 6: REAL CALLS IN PARALLEL")
    print("----------------------------------------")

    aclient = AsyncOpenAI()

    async def ask(question):
        t0 = time.perf_counter()
        r = await aclient.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": question},
            ],
        )

        cost = (
            r.usage.prompt_tokens * PRICE_IN
            + r.usage.completion_tokens * PRICE_OUT
        ) / 1_000_000

        return (
            r.choices[0].message.content,
            time.perf_counter() - t0,
            cost,
        )

    three = [
        "What is RAG in one sentence?",
        "Why might an LLM hallucinate?",
        "What is a system prompt?",
    ]

    # Three calls one after another
    t0 = time.perf_counter()
    one_by_one = [await ask(q) for q in three]
    seq_s = time.perf_counter() - t0
    # Three calls together
    t0 = time.perf_counter()
    together = await asyncio.gather(*(ask(q) for q in three))
    par_s = time.perf_counter() - t0
    print(
        f"one after another : {seq_s:.2f} s   "
        f"(calls took {', '.join(f'{s:.2f}' for _, s, _ in one_by_one)} s)"
    )
    print(
        f"together          : {par_s:.2f} s   "
        f"(calls took {', '.join(f'{s:.2f}' for _, s, _ in together)} s)"
    )
    print(
        f"cost of the six calls: "
        f"${sum(c for *_, c in one_by_one + together):.6f}"
    )
    await aclient.close()




# ============================================================
# SECTION 7 — LAB STEP 1: PIPELINE PACKAGE VERIFICATION
# ============================================================

RUN_CAPSTONE = True


def verify_notebook():
    """
    Original instructor-provided Section 7 verification.
    Follows the Week 2 Day 1 notebook.
    """

    from pydantic import ValidationError
    from pipeline.settings import Settings, ROOT
    from pipeline.models import Question, Answer, RunSummary

    print("\nSECTION 7: NOTEBOOK VERIFICATION")
    print("-" * 50)

    s = Settings()

    print(
        "model      :", s.model,
        "· temperature", s.temperature,
        "· batch_size", s.batch_size,
        "· max_tries", s.max_tries
    )

    print("db_path    :", s.db_path.relative_to(ROOT))

    for bad in ({"batch_size": 0}, {"temperature": 3}):
        try:
            Settings(**bad)

        except ValidationError as exc:
            e = exc.errors()[0]

            print(
                f"refused    : {e['loc'][0]}={e['input']!r} · {e['type']}"
            )

    a = Answer(
        question="q",
        text="a",
        cost_usd=0.00004,
        latency_s=0.9
    )

    print("Answer ok  :", a.model_dump())

    try:
        Answer(
            question="q",
            text="a",
            cost_usd=-1,
            latency_s=0.9
        )

    except ValidationError as exc:
        print(
            "refused    : cost_usd=-1 ·",
            exc.errors()[0]["type"]
        )


def verify_expanded():
    """
    Expanded verification of all Lab Step 1 components:
    models, settings, validation, paths and JSON logging.
    """

    from pydantic import ValidationError

    from pipeline.settings import Settings, ROOT

    from pipeline.models import Question, Answer, RunSummary
    from pipeline.logging_config import get_logger

    print("\n" + "=" * 65)
    print("SECTION 7: EXPANDED PIPELINE VERIFICATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Verify default settings
    # --------------------------------------------------------

    settings = Settings()

    print(
        "model      :", settings.model,
        "· temperature", settings.temperature,
        "· batch_size", settings.batch_size,
        "· max_tries", settings.max_tries
    )

    print("db_path    :", settings.db_path.relative_to(ROOT))

    # --------------------------------------------------------
    # 2. Verify invalid settings
    # --------------------------------------------------------

    for bad in (
        {"batch_size": 0},
        {"temperature": 3},
        {"max_tries": 0},
        {"batch_size": 21},
    ):
        try:
            Settings(**bad)

        except ValidationError as exc:
            error = exc.errors()[0]

            print(
                f"refused    : {error['loc'][0]}="
                f"{error['input']} · {error['type']}"
            )

    # --------------------------------------------------------
    # 3. Verify Question model
    # --------------------------------------------------------

    question = Question(text="What is RAG?")

    print("Question ok:", question.model_dump())

    try:
        Question(text="")

    except ValidationError as exc:
        print(
            "refused    : empty question ·",
            exc.errors()[0]["type"]
        )

    # --------------------------------------------------------
    # 4. Verify Answer model
    # --------------------------------------------------------

    answer = Answer(
        question="q",
        text="a",
        cost_usd=0.00004,
        latency_s=0.9
    )

    print("Answer ok  :", answer.model_dump())

    try:
        Answer(
            question="q",
            text="a",
            cost_usd=-1,
            latency_s=0.9
        )

    except ValidationError as exc:
        print(
            "refused    : cost_usd=-1 ·",
            exc.errors()[0]["type"]
        )

    # --------------------------------------------------------
    # 5. Verify RunSummary model
    # --------------------------------------------------------

    summary = RunSummary(
        started_at=1.0,
        elapsed_s=2.0,
        model="gpt-4o-mini",
        n_questions=1,
        n_failed=0,
        n_retries_total=0,
        total_cost_usd=0.00004,
        cost_per_query=0.00004,
        latency_p50_s=0.9,
        latency_p95_s=0.9
    )

    print("RunSummary : validated successfully")

    # --------------------------------------------------------
    # 6. Verify JSON logger
    # --------------------------------------------------------

    logger = get_logger(
        log_path=ROOT / "logs" / "pipeline.log"
    )

    logger.info("Expanded Section 7 verification complete")

    print("JSON logger: verified")

    # --------------------------------------------------------
    # 7. Final result
    # --------------------------------------------------------

    print("-" * 65)
    print("All pipeline components verified")
    print("=" * 65)


# ============================================================
# SECTION 7 EXECUTION CONTROL
# ============================================================

if RUN_CAPSTONE:
    # Original instructor notebook verification
    verify_notebook()

else:
    # Expanded Lab Step 1 verification
    verify_expanded()


# ------------------------------------------------------------
# THE MAIN SCRIPT BODY
# ------------------------------------------------------------

async def main():
    await section4_sync_vs_async()
    await section5_async_keywords()
    await section6_real_calls_parallel()


if __name__ == "__main__":
    # Uncomment this line when you want to execute Sections 4–6.
    # asyncio.run(main())
    pass
