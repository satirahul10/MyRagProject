# Week 3 stress notes

## 1. Bad requests
- What I sent:
  - Empty JSON body: `{}`
  - Wrong field: `{"q": "What is RAG?"}`
  - Wrong type: `{"question": 42}`
  - Broken JSON: `{"question": "What is RAG?"`
- What happened:
  - Empty body: HTTP 422, `missing`.
  - Wrong field: HTTP 422, `missing`.
  - Wrong type: HTTP 422, `string_type`.
  - Broken JSON: HTTP 422, `json_invalid`.
  - All four requests were rejected by API validation.
- What I'd change:
  - Keep request validation at the API boundary.
  - Consider adding a maximum question length to control unusually large inputs and potential model costs.

## 2. A 5,000-character question
- What I sent:
  - A 5,200-character question created by repeating:
    `Please summarize the company policy on remote work. `
    100 times.
  - Sent to `POST /ask_batched`.
- What happened (status, seconds, cost, compared with a one-line question):
  - HTTP status: 200.
  - Response time: 1.9 seconds.
  - Reported model-call cost: $0.000224.
  - A one-line baseline was not measured, so a direct comparison is not yet available.
- What I'd change:
  - Consider introducing a configurable maximum question length.
  - Measure input-token cost for different question lengths before choosing the limit.

## 3. A disconnect mid-stream
- What I sent:
  - A request to `POST /ask` asking:
    `Explain async in five sentences.`
  - Used curl with `--max-time 3` to stop after approximately three seconds.
- What happened (curl, terminal 1, /health afterwards):
  - Curl received 201 bytes of the streamed answer.
  - Curl then reported error 28: operation timed out after approximately 3 seconds.
  - The subsequent `/health` request returned `{"status":"ok"}`.
  - The API remained healthy after the client disconnected.
- What I'd change:
  - Keep the service available when an individual client disconnects.
  - In a future improvement, monitor and handle disconnected clients and cancellation of unnecessary streaming work.

## 4. 20 requests, 5 at a time
- What I sent:
  - 20 questions covering RAG, embeddings, vector databases, chunking and retrievers.
  - Used asynchronous HTTP requests with a semaphore limiting concurrency to 5.
- What happened (succeeded, p50, p95, anything else):
  - Successful requests: 20/20.
  - Total duration: 9.7 seconds.
  - p50 latency: 2.30 seconds.
  - p95 latency: 2.78 seconds.
  - Other results: none.
- What I'd change:
  - Keep concurrency limits configurable.
  - Repeat the test with larger request counts and different concurrency levels before deciding production capacity.
