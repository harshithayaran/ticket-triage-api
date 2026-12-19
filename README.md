# AI Support Ticket Triage API

An asynchronous FastAPI backend for managing customer support tickets and generating tone-controlled AI draft replies—both individually and concurrently in batches.

Built with production API hygiene: strict Pydantic v2 contracts, response masking to prevent internal data leaks, fail-fast checks before calling external LLMs, explicit upstream error mapping, and an offline mock mode for zero-cost local testing.

---

## Key Engineering Highlights

- **Non-Blocking Async LLM Integration:** Uses a single shared `AsyncOpenAI` client (reusing HTTP connections) with a FastAPI `lifespan` hook for clean socket shutdown.
- **Concurrent Batch Processing:** `POST /tickets/draft-batch` executes up to 5 LLM draft calls in parallel using `asyncio.gather()` (~1.5s total latency for 3 tickets in mock mode vs. ~4.5s sequentially).
- **Strict Input & Output Contracts (Pydantic v2):**
  - Blocks unexpected/mass-assignment fields via `ConfigDict(extra="forbid")`.
  - Normalizes and validates `priority` (`low`, `medium`, `high`) and `tone` (`formal`, `friendly`, `concise`) with `@field_validator`.
  - Masks internal fields (`customer_ip`) on all single and list endpoints using `response_model`.
- **Fail-Fast & Honest Error Mapping:** Validates input (`422`) and checks ticket existence (`404`) *before* invoking the LLM. Maps upstream provider failures to `504 Gateway Timeout` and `502 Bad Gateway` (never leaking raw `500`s or returning `401` on server-key failures).
- **Provider Portable & Offline Testable:** Swap between Groq, OpenAI, or local Ollama by changing `LLM_BASE_URL` in `.env`, or run locally for free with `MOCK_LLM=true`.

---

## Tech Stack

- **Framework:** FastAPI + Uvicorn (ASGI)
- **Validation:** Pydantic v2
- **Async & LLM Client:** `asyncio`, `AsyncOpenAI` (OpenAI-compatible SDK)
- **Configuration:** `python-dotenv`

---

## Project Structure

```text
ticket-triage-api/
├── ticket_api.py       # FastAPI app, Pydantic schemas, async LLM helpers & routes
├── requirements.txt    # Pinned Python dependencies
├── .env.example        # Environment variable template (safe to commit)
├── .gitignore          # Excludes .env, .venv/, and __pycache__/
└── README.md
