
# ============================================================
# WEEK 3 - DAY 2
# Topic: Tests and the Contract
# Section 0: Setup
#
# Purpose:
# Import the Python modules and third-party libraries that
# we will use throughout today's exercises.
# ============================================================


# ------------------------------------------------------------
# 1. Python standard-library imports
# ------------------------------------------------------------

import asyncio
# Used to run asynchronous operations.
# We need this because FastAPI and our model-calling functions
# use async/await.

import json
# Used to work with JSON data.
# JSON is the common data format used by APIs.

import os
# Provides operating-system-related functionality.
# For example, environment variables and file-system operations.

import re
# Provides regular-expression functionality.
# Useful when searching or validating text patterns.

import subprocess
# Allows Python to execute external programs and commands.

import sys
# Provides information about the current Python interpreter.
# We will use it to check the installed Python version.

import time
# Provides timing functions.
# We will use it to measure how long operations take.


# ------------------------------------------------------------
# 2. File and directory handling
# ------------------------------------------------------------

from pathlib import Path

# Path provides an object-oriented way to work with
# file and directory paths.
#
# It is generally easier and safer than manually joining
# directory names using strings.


# ------------------------------------------------------------
# 3. Testing and mocking
# ------------------------------------------------------------

from unittest.mock import AsyncMock, patch

# AsyncMock:
# Creates a fake asynchronous function.
# We can use it instead of calling an actual external service.
#
# patch:
# Temporarily replaces a real function or object with a fake one.
# This helps us test our code without depending on external systems.
#
# We will study these concepts in detail in Section 2.


# ------------------------------------------------------------
# 4. Third-party libraries
# ------------------------------------------------------------

import httpx
# HTTPX is an HTTP client.
# It allows Python applications to send HTTP requests
# to other services and APIs.

import numpy as np
# NumPy provides numerical and array operations.
# It is commonly used for numerical computing and data processing.


# ------------------------------------------------------------
# 5. FastAPI imports
# ------------------------------------------------------------

from fastapi import FastAPI, HTTPException

# FastAPI:
# Used to create HTTP APIs and define endpoints.
#
# HTTPException:
# Used to return an HTTP error response when something goes wrong.
# For example, HTTP 502 when an external service fails.


# ------------------------------------------------------------
# 6. Pydantic imports
# ------------------------------------------------------------

from pydantic import BaseModel, Field

# BaseModel:
# Used to define structured data models.
# FastAPI uses these models to validate incoming request data
# and structure outgoing response data.
#
# Field:
# Used to add validation rules to model fields.
# Example: minimum text length or numeric limits.


# ------------------------------------------------------------
# 7. Verify the installed Python version
# ------------------------------------------------------------

print(
    "Python :",
    sys.version.split()[0],
    "✓" if sys.version_info >= (3, 10)
    else "✗ (needs 3.10 or later)"
)

# Explanation:
#
# sys.version:
# Returns information about the currently running Python version.
#
# split():
# Separates the version string into parts.
#
# [0]:
# Selects the first part, which contains the version number.
#
# sys.version_info:
# Provides the Python version as structured information.
#
# (3, 10):
# Represents the minimum required version: Python 3.10.
#
# >=:
# Checks whether the installed version is greater than
# or equal to Python 3.10.
#
# The conditional expression prints:
#   ✓  if the installed version is sufficient.
#   ✗  if the installed version is too old.


# ============================================================
# WEEK 3 - DAY 2
# SECTION 1: TESTING IS NOT EVALUATION
#
# Learning objectives:
# 1. Understand deterministic testing.
# 2. Understand the assert statement.
# 3. Learn Arrange-Act-Assert.
# 4. Understand why model evaluation differs from testing.
# ============================================================


# ------------------------------------------------------------
# PART 1: COST CALCULATION FUNCTION
# ------------------------------------------------------------

def cost_usd(
    tokens_in,
    tokens_out,
    price_in=0.15,
    price_out=0.60
):
    """
    Calculate the estimated LLM API cost in USD.

    Parameters
    ----------
    tokens_in : int
        Number of input tokens.

    tokens_out : int
        Number of output tokens.

    price_in : float
        Price per one million input tokens.
        Default value is $0.15.

    price_out : float
        Price per one million output tokens.
        Default value is $0.60.

    Returns
    -------
    float
        Total API cost in USD.
    """

    # Calculate the input-token cost.
    input_cost = tokens_in * price_in

    # Calculate the output-token cost.
    output_cost = tokens_out * price_out

    # Add both costs and divide by one million
    # because the prices are quoted per million tokens.
    total_cost = (input_cost + output_cost) / 1_000_000

    # Return the final cost.
    return total_cost


# ------------------------------------------------------------
# PART 2: WRITE OUR FIRST TEST
# ------------------------------------------------------------

def test_cost_of_the_week1_example():
    """
    Test the cost calculation using the Week 1 example.

    This test follows Arrange-Act-Assert.
    """

    # ARRANGE
    # Prepare the input values for the test.
    tokens_in = 1_000
    tokens_out = 500

    # ACT
    # Execute the function using the arranged inputs.
    cost = cost_usd(tokens_in, tokens_out)

    # ASSERT
    # Verify that the result is exactly what we expect.
    assert cost == 0.00045


# ------------------------------------------------------------
# PART 3: EXECUTE THE TEST
# ------------------------------------------------------------

# Call the test function.
# If the assertion is correct, Python continues normally.
test_cost_of_the_week1_example()

# Print a success message after the test completes.
print("passed")


# ------------------------------------------------------------
# PART 4: INTENTIONALLY DEMONSTRATE A FAILED TEST
# ------------------------------------------------------------

# Here we deliberately provide an incorrect expected value.
#
# The actual result is 0.00045.
# We intentionally compare it against 0.0005.
#
# Python raises AssertionError because the values differ.
# We catch that exception so the program can continue.

try:

    assert cost_usd(1_000, 500) == 0.0005, (
        "expected the Week 1 example to cost $0.0005"
    )

except AssertionError as exc:

    # Display the failure message.
    print("failed:", exc)


# ============================================================
# END OF SECTION 1
# ============================================================




# ============================================================
# WEEK 3 - DAY 2
# SECTION 2: REPLACE THE BOUNDARY YOU DON'T CONTROL
#
# Purpose:
# Test application logic without making actual LLM API calls.
#
# Concepts:
#   1. AsyncMock
#   2. side_effect
#   3. patch.object()
#   4. Retry logic
#   5. Mock call tracking
# ============================================================


# ------------------------------------------------------------
# PART 1: IMPORT SIMPLE NAMESPACE
# ------------------------------------------------------------

from types import SimpleNamespace

# SimpleNamespace creates a simple object whose attributes
# can be assigned directly.
#
# We use it here to create an object called svc.
# It will act as a simplified service/module that contains
# our call_model function.


# ------------------------------------------------------------
# PART 2: CREATE A SIMULATED MODEL-CALL FUNCTION
# ------------------------------------------------------------

async def call_model(question):
    """
    Represents the actual asynchronous model-call function.

    In a real application, this function would communicate
    with an external LLM service over the network.

    In this demonstration, we deliberately prevent a real
    network call.
    """

    # If this original function is called, raise an error.
    # This protects the demonstration from making a real call.
    raise RuntimeError("no network in this demo")


# Create a service-like object containing call_model.
svc = SimpleNamespace(call_model=call_model)


# ------------------------------------------------------------
# PART 3: CREATE A RETRY FUNCTION
# ------------------------------------------------------------

async def answer_with_retry(question, tries=3):
    """
    Call the model and retry when a ConnectionError occurs.

    Parameters:
        question:
            The question sent to the model.

        tries:
            Maximum number of attempts.
            Default is 3.

    Returns:
        A tuple containing:
            1. Model response
            2. Retry/attempt index
    """

    # range(tries) generates the attempt indexes.
    # With tries=3, the indexes are 0, 1 and 2.
    for attempt in range(tries):

        try:
            # Call the asynchronous model function.
            # await waits for its result.
            #
            # Return both:
            #   - the model response
            #   - the current attempt index
            return await svc.call_model(question), attempt

        except ConnectionError:

            # Only ConnectionError is handled here.
            # Other exceptions are not silently retried.

            # Check whether this is the final attempt.
            if attempt == tries - 1:

                # There are no more attempts available.
                # Raise the error to the caller.
                raise

            # Wait before trying again.
            #
            # 2 ** attempt means:
            # Attempt 0: wait 1 second
            # Attempt 1: wait 2 seconds
            #
            # This is exponential backoff.
            await asyncio.sleep(2 ** attempt)


# ------------------------------------------------------------
# PART 4: CREATE A CONTROLLED FAKE MODEL
# ------------------------------------------------------------

# AsyncMock creates a fake asynchronous function.
#
# side_effect defines the result of each successive call:
#
# First call  -> ConnectionError("1")
# Second call -> ConnectionError("2")
# Third call  -> "the answer"

flaky = AsyncMock(
    side_effect=[
        ConnectionError("1"),
        ConnectionError("2"),
        "the answer"
    ]
)


# ------------------------------------------------------------
# PART 5: PATCH THE MODEL FUNCTION AND WAIT FUNCTION
# ------------------------------------------------------------

# patch.object temporarily replaces svc.call_model with flaky.
#
# patch("asyncio.sleep", AsyncMock()) replaces the actual
# waiting function with a fake asynchronous function.
#
# This means the test does not actually wait 1 + 2 seconds.
#
# Both replacements are active only inside this with block.

with patch.object(svc, "call_model", flaky), \
     patch("asyncio.sleep", AsyncMock()):

    # Record the starting time.
    t0 = time.perf_counter()

    # Execute the retry function.
    #
    # The first two attempts fail.
    # The third attempt succeeds.
    text, retries = asyncio.run(
        answer_with_retry("What is RAG?")
    )

    # Calculate elapsed execution time.
    elapsed = time.perf_counter() - t0


# ------------------------------------------------------------
# PART 6: DISPLAY THE RESULTS
# ------------------------------------------------------------

# Display the successful response and retry count.
print(
    "returned :",
    text,
    "· retries",
    retries
)

# Display how many times the fake model was called
# and how long the operation took.
print(
    "calls    :",
    flaky.call_count,
    "· took",
    "under 0.1 s" if elapsed < 0.1 else "too long"
)

# Display the arguments passed to the first fake-model call.
print(
    "args     :",
    flaky.call_args_list[0].args
)


# ============================================================
# END OF RETRY DEMONSTRATION
# ============================================================



# ============================================================
# SECTION 2 - PART 2
# TEST A FASTAPI ENDPOINT WITHOUT STARTING A SERVER
# ============================================================


# ------------------------------------------------------------
# PART 1: IMPORT TESTCLIENT
# ------------------------------------------------------------

from fastapi.testclient import TestClient

# TestClient lets us send HTTP requests directly to a FastAPI
# application without starting a separate Uvicorn server.


# ------------------------------------------------------------
# PART 2: DEFINE THE REQUEST MODEL
# ------------------------------------------------------------

class Question(BaseModel):
    """
    Defines the structure of the incoming API request.

    The API expects a JSON object containing a question field.
    """

    question: str = Field(min_length=1)

    # question must be a string.
    # min_length=1 means an empty string is not allowed.


# ------------------------------------------------------------
# PART 3: DEFINE THE RESPONSE MODEL
# ------------------------------------------------------------

class Answer(BaseModel):
    """
    Defines the structure of the API response.

    The API will return three fields:
        content
        cost_usd
        retries
    """

    content: str
    cost_usd: float
    retries: int


# ------------------------------------------------------------
# PART 4: CREATE A FASTAPI APPLICATION
# ------------------------------------------------------------

demo = FastAPI()

# This is a small demonstration application.
# It is separate from our actual capstone application.


# ------------------------------------------------------------
# PART 5: DEFINE THE API ENDPOINT
# ------------------------------------------------------------

@demo.post("/ask_batched", response_model=Answer)
async def ask_batched(q: Question):
    """
    Accept a question and return a structured answer.

    FastAPI automatically validates the incoming request
    against the Question model.
    """

    try:

        # Call our retry function.
        # This uses svc.call_model, which we will mock below.
        text, retries = await answer_with_retry(q.question)

    except Exception as exc:

        # If the model call fails, return HTTP 502.
        #
        # type(exc).__name__ gives the exception class name,
        # for example ConnectionError.
        raise HTTPException(
            status_code=502,
            detail=f"model call failed: {type(exc).__name__}"
        )

    # Construct the structured response.
    return Answer(
        content=text,
        cost_usd=0.0,
        retries=retries
    )


# ------------------------------------------------------------
# PART 6: CREATE THE TEST CLIENT
# ------------------------------------------------------------

client = TestClient(demo)

# The client communicates directly with the demo FastAPI app.
# No separate web server is required.


# ------------------------------------------------------------
# PART 7: TEST A SUCCESSFUL REQUEST
# ------------------------------------------------------------

# Replace the model dependency with an AsyncMock.
#
# The fake model immediately returns:
# "RAG grounds answers."
#
# No real LLM request is made.

with patch.object(
    svc,
    "call_model",
    AsyncMock(return_value="RAG grounds answers.")
):

    # Send a POST request with valid JSON.
    r = client.post(
        "/ask_batched",
        json={"question": "What is RAG?"}
    )

# Display the HTTP status and response body.
print("contract :", r.status_code, r.json())


# ------------------------------------------------------------
# PART 8: TEST REQUEST VALIDATION
# ------------------------------------------------------------

# Send an empty JSON object.
#
# The required question field is missing.
# FastAPI should reject this request automatically.

r = client.post(
    "/ask_batched",
    json={}
)

print("422      :", r.status_code)


# ------------------------------------------------------------
# PART 9: TEST A FAILED MODEL CALL
# ------------------------------------------------------------

# Configure the fake model to raise ConnectionError.
#
# The retry function will attempt the call three times.
# We also mock asyncio.sleep so that retries do not wait.

with patch.object(
    svc,
    "call_model",
    AsyncMock(side_effect=ConnectionError("down"))
), patch(
    "asyncio.sleep",
    AsyncMock()
):

    # Send another valid request.
    r = client.post(
        "/ask_batched",
        json={"question": "What is RAG?"}
    )

# Display the resulting HTTP status and error response.
print("502      :", r.status_code, r.json())


# ============================================================
# END OF SECTION 2 - FASTAPI TESTCLIENT DEMONSTRATION
# ============================================================



# ============================================================
# WEEK 3 - DAY 2
# SECTION 3: THE CONTRACT CHECK - ADDITIVE OR BREAKING?
#
# Purpose:
# Compare two versions of an API response model and identify
# whether a proposed change is backward-compatible or breaking.
#
# Concepts:
#   1. API Contract
#   2. Backward Compatibility
#   3. Additive Changes
#   4. Breaking Changes
#   5. Pydantic JSON Schema
#   6. Comparing Model Fields
#   7. API Versioning (v1 and v2)
# ============================================================


# ------------------------------------------------------------
# STEP 1: CREATE THE CONTRACT COMPARISON FUNCTION
# ------------------------------------------------------------

def contract_changes(old, new):

    # Convert both Pydantic models into JSON Schema dictionaries.
    # old = existing API response model
    # new = proposed API response model
    a, b = old.model_json_schema(), new.model_json_schema()

    # Extract all field definitions from both schemas.
    fa, fb = a["properties"], b["properties"]

    # Identify required fields in both versions.
    ra, rb = set(a.get("required", [])), set(b.get("required", []))

    # Store detected changes.
    out = []

    # Check fields removed from the new model.
    # Removing an existing response field is breaking.
    for f in fa.keys() - fb.keys():
        out.append(("breaking", f"removed `{f}`"))

    # Check fields added to the new model.
    # Adding a response field is additive.
    for f in fb.keys() - fa.keys():
        out.append(("additive", f"new `{f}`"))

    # Check fields that exist in both versions.
    for f in fa.keys() & fb.keys():

        # Changing the data type is breaking.
        if fa[f].get("type") != fb[f].get("type"):
            out.append((
                "breaking",
                f"`{f}` type {fa[f].get('type')} → {fb[f].get('type')}"
            ))

        # A previously required field becoming optional is
        # classified as breaking by this notebook's check.
        elif f in ra and f not in rb:
            out.append(("breaking", f"`{f}` may now be missing"))

    # Return detected changes.
    # If no changes exist, report that the contract is unchanged.
    return sorted(out) or [("same", "no change")]


# ------------------------------------------------------------
# STEP 2: DEFINE THE ORIGINAL API RESPONSE MODEL (VERSION 1)
# ------------------------------------------------------------

class AnswerV1(BaseModel):
    content: str
    cost_usd: float
    retries: int


# ------------------------------------------------------------
# STEP 3: DEFINE A PROPOSED ADDITIVE CHANGE
# ------------------------------------------------------------

# Add a new optional confidence field.
# Existing callers can continue using the original fields.

class AddConfidence(BaseModel):
    content: str
    cost_usd: float
    retries: int
    confidence: float | None = None


# ------------------------------------------------------------
# STEP 4: DEFINE A PROPOSED BREAKING CHANGE - FIELD RENAMED
# ------------------------------------------------------------

# Rename "content" to "text".
# Old callers expecting "content" may stop working.

class RenameContent(BaseModel):
    text: str
    cost_usd: float
    retries: int


# ------------------------------------------------------------
# STEP 5: DEFINE A PROPOSED BREAKING CHANGE - TYPE CHANGED
# ------------------------------------------------------------

# Change cost_usd from float to str.
# Old callers expecting a number may stop working.

class CostAsText(BaseModel):
    content: str
    cost_usd: str
    retries: int


# ------------------------------------------------------------
# STEP 6: COMPARE ALL PROPOSED MODELS WITH VERSION 1
# ------------------------------------------------------------

for candidate in (AnswerV1, AddConfidence, RenameContent, CostAsText):

    # Compare the original response model with the candidate model.
    changes = contract_changes(AnswerV1, candidate)

    # If any change is breaking, a new API version is needed.
    verdict = (
        "v2 needed"
        if any(k == "breaking" for k, _ in changes)
        else "still v1"
    )

    # Display the model name, version decision and detected changes.
    print(
        f"{candidate.__name__:<14} "
        f"{verdict:<10} "
        f"{'; '.join(f'{k}: {d}' for k, d in changes)}"
    )