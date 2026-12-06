"""Week 2 Day 1 - Section 0: Environment verification."""
import os
import sys
from pathlib import Path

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