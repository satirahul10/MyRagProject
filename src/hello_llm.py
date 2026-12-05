# %pip install -q openai python-dotenv numpy    # your own machine only

import os, sys, time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()
                               # reads .env if there is one; a key already set (Vocareum's) wins
print("Python     :", sys.version.split()[0], "✓" if sys.version_info >= (3, 10) else "✗ (needs 3.10 or later)")
print("OpenAI key :", "set ✓" if os.environ.get("OPENAI_API_KEY") else "MISSING ✗ (see the lab guide, Troubleshooting)")

client = OpenAI()                               # reads OPENAI_API_KEY from the environment: the key never appears in code
MODEL = "gpt-4o-mini"                           # the programme's default model: fast, cheap, good enough to start
print("Model      :", MODEL)

SYSTEM_PROMPT = "You are concise."



def call(question, system=SYSTEM_PROMPT, temperature=0):
    """Send a question and return the complete API response."""

    response = client.chat.completions.create(
        model=MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question}
        ]
    )

    return response


def ask(question, system=SYSTEM_PROMPT, temperature=0):
    """Send a question and return only the answer."""

    response = call(
        question,
        system=system,
        temperature=temperature
    )

    return response.choices[0].message.content




##------Send one question to the model and get answer---------

messages = [
    {"role": "system", "content": "You are concise."},
    {"role": "user", "content": "What is RAG in one sentence?"},
]

t0 = time.perf_counter()
resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0)
seconds = time.perf_counter() - t0

print(resp.choices[0].message.content)
print(f"\n({seconds:.2f} s)")

##--------Read the part of the response like token used etc-------------
print("model         :", resp.model)
print("finish_reason :", resp.choices[0].finish_reason)     # "stop" = the model finished; "length" = it hit a token limit
print("tokens in     :", resp.usage.prompt_tokens)          # your messages, as the model counts them
print("tokens out    :", resp.usage.completion_tokens)      # the answer

PRICE_IN, PRICE_OUT = 0.15, 0.60    # USD per 1M tokens for gpt-4o-mini: the list price when written; check the OpenAI pricing page
cost = resp.usage.prompt_tokens * PRICE_IN / 1_000_000 + resp.usage.completion_tokens * PRICE_OUT / 1_000_000
print(f"cost          : ${cost:.6f}")
print(f"×1,000 calls  : ${cost * 1000:.4f}")

##----------The system Prompt and temprature example---------------
question = "Explain what an API is."
for system in ["You are concise.", "You are a patient teacher. Use one everyday analogy and no jargon."]:
    r = client.chat.completions.create(model=MODEL, temperature=0, messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": question}])
    print(f"--- system: {system}\n{r.choices[0].message.content}\n")

##-another example-----
naming = [{"role": "system", "content": "You are concise."},
          {"role": "user", "content": "Suggest one name for an assistant that answers questions about company documents. Reply with the name only."}]
for t in (0, 1.0):
    for run in (1, 2):
        r = client.chat.completions.create(model=MODEL, temperature=t, messages=naming)
        print(f"temperature {t:<3} · run {run}: {r.choices[0].message.content}")

##-------Ceated a Repo named MyRagProject-----------
RUN_CAPSTONE = True

QUESTIONS = [
    "What is RAG in one sentence?",
    "Why might an LLM hallucinate?",
    "Name three uses of vector databases.",
]

if RUN_CAPSTONE:
    import re
    from datetime import datetime, timezone

    # Find project root (one level above src)
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    runs = PROJECT_ROOT / "docs" / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    print("\nStarting Capstone...")
    print("model:", MODEL, "· system prompt:", repr(SYSTEM_PROMPT))
    print(ask("Say hello in one sentence."))

    for i, q in enumerate(QUESTIONS, 1):
        r = call(q)
        slug = "-".join(
            re.findall(r"[a-z0-9]+", q.lower())[:4]
        ) or "question"
        path = runs / f"{i:02d}-{slug}.md"
        path.write_text(
            f"# Run {i:02d}\n\n"
            f"- **When:** {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC\n"
            f"- **Model:** {r.model} · temperature 0\n"
            f"- **System prompt:** {SYSTEM_PROMPT}\n"
            f"- **Tokens:** {r.usage.prompt_tokens} in / "
            f"{r.usage.completion_tokens} out · "
            f"finish: {r.choices[0].finish_reason}\n\n"
            f"## Question\n\n{q}\n\n"
            f"## Answer\n\n{r.choices[0].message.content}\n",
            encoding="utf-8"
        )
        print("wrote", path)
    print("\nCapstone completed successfully!")


##--------Home Assignment Day1 -------------------------

# ==================================================
# PART A - ONE QUESTION, FOUR SYSTEM PROMPTS
# ==================================================

RUN_CAPSTONE = True
# Change this to a question about your study material
MY_QUESTION = "What is RAG in one sentence?"

PROMPTS = {
    "A - concise": "You are concise.",
    "B - new-starter guide":
        "You are explaining to a new employee on their first day. "
        "Use plain words and one example.",
    "C - poet":
        "You are a poet. Answer in short rhyming lines.",
    "D - impatient expert":
        "You are a brilliant but impatient expert. "
        "Be accurate and skip all pleasantries.",
}

if RUN_CAPSTONE:
    out = [
        f"# Week 1 practice\n\n"
        f"**Question (the same in every run):** {MY_QUESTION}\n"
    ]
    for name, system in PROMPTS.items():
        answer = ask(MY_QUESTION, system=system)
        out.append(
            f"## Prompt {name}\n\n"
            f"**System prompt:** {system}\n\n"
            f"{answer}\n"
        )
        print(f"\n--- {name} ---")
        print(answer)

    out.append(
        "\n## What changed?\n\n"
        "Write 2-3 sentences: What stayed the same? "
        "What changed most? When would you change the system prompt?\n"
    )
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    notes = PROJECT_ROOT / "docs" / "runs" / "week1-practice.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    if notes.exists():
        print("\nAlready exists, not overwritten:", notes)
    else:
        notes.write_text("\n".join(out), encoding="utf-8")
        print("\nSaved:", notes)



# ==================================================
# PART B - TEMPERATURE EXPERIMENT
# ==================================================
if RUN_CAPSTONE:
    print("\n\nPART B - TEMPERATURE EXPERIMENT")
    for t in (0, 1.0):
        answers = [
            ask(MY_QUESTION, temperature=t)
            for _ in range(3)
        ]
        print(
            f"\nTemperature {t}: "
            f"{len(set(answers))} distinct answer(s) out of 3"
        )
        for answer in answers:
            print("  -", answer.replace("\n", " ")[:160])


# ==================================================
# PART C - CONVERSATION HISTORY EXPERIMENT
# ==================================================
if RUN_CAPSTONE:
    print("\n\nPART C - CONVERSATION HISTORY EXPERIMENT")
    # First question
    first = ask(MY_QUESTION)
    # Follow-up question
    follow_up = "Give one example of that."
    # Experiment 1: Send previous conversation history
    with_history = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": MY_QUESTION},
            {"role": "assistant", "content": first},
            {"role": "user", "content": follow_up}
        ]
    ).choices[0].message.content

    print("\nWITH EARLIER TURN:")
    print(with_history)
    # Experiment 2: Send only the follow-up question
    alone = ask(follow_up)
    print("\nWITHOUT EARLIER TURN:")
    print(alone)
