# Legal Document Orchestrator

A durable FastAPI service that coordinates PDF OCR, indexing, summarization, and document chat. PostgreSQL stores the state machine, pipeline jobs, and chat history. A mock ML service makes the entire system locally runnable.

## Run

Requirements: Docker with Docker Compose.

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`, interactive OpenAPI documentation at `http://localhost:8000/docs`, and the mock ML service at `http://localhost:8001`.

Run the complete integration suite with one command:

```bash
docker compose --profile test up --build --abort-on-container-exit --exit-code-from tests
```

Remove containers and test data afterward with `docker compose --profile test down -v`.

## API

All application routes use `/api/v1`.

### Upload and process a PDF

```http
POST /api/v1/documents/ocr
Content-Type: multipart/form-data
Idempotency-Key: optional-client-key

file=<PDF>
```

The call returns `201` only after OCR is complete. Indexing and summarization continue in the worker. Invalid or missing PDFs return `400`, files larger than 20 MB return `413`, and PDFs over 100 pages return `422`. An exhausted OCR failure returns `502`, or `504` for a timeout.

If local persistence fails after validation, the service records the document as `UPLOAD_FAILED` with a human-readable `processing_error` before returning `500`. Concurrent uploads with the same `Idempotency-Key` are serialized in PostgreSQL and return the same document rather than creating duplicates.

The document response contains:

```json
{
	"id": "uuid",
	"filename": "contract.pdf",
	"content_type": "application/pdf",
	"size_bytes": 1234,
	"page_count": 4,
	"status": "COMPLETED",
	"processing_error": null,
	"index_metadata": {"index_id": "uuid", "chunk_count": 1},
	"summary": "...",
	"created_at": "...",
	"updated_at": "..."
}
```

### Documents

- `GET /api/v1/documents/{id}` returns current state and outputs.
- `GET /api/v1/documents?limit=20&cursor=...` lists newest first.
- `DELETE /api/v1/documents/{id}` deletes ML data, the local PDF, sessions, and messages.

Failed documents remain queryable with `processing_error`. Cursors are opaque and stable across equal timestamps.

### Sessions and chat

Create a session:

```http
POST /api/v1/sessions
Content-Type: application/json

{"document_id":"uuid"}
```

Ask a question:

```http
POST /api/v1/sessions/{id}/messages
Content-Type: application/json

{"question":"What are the termination clauses?"}
```

The answer uses `text/event-stream` with `token`, `done`, and `error` events. The user message is committed before streaming begins. The assembled assistant message is committed before `done` is emitted. Documents not in `COMPLETED` state return `422`.

`GET /api/v1/sessions/{id}/messages?limit=50&cursor=...` returns history oldest first.

## Design

The API writes durable jobs to PostgreSQL. Workers claim jobs using row locks with `SKIP LOCKED`, which permits multiple worker replicas without duplicate claims. Each job has a lease; another worker can recover it after a process crash.

Stage completion is transactional: output storage, the document transition, and creation of the next job commit together. A unique `(document_id, stage)` constraint prevents duplicate stage jobs. Stable per-stage idempotency keys protect repeated ML calls after ambiguous failures.

All OCR, indexing, and summarization requests acquire one of ten PostgreSQL advisory locks. The locks are global across API and worker replicas and are automatically released if a process or database connection dies. Chat is intentionally outside this limit. Retryable `429`, network, timeout, and `5xx` failures use bounded exponential backoff with jitter.

Uploads use a shared Docker volume so a worker can access files written by any API replica. Production deployment would replace this with object storage. Tables are created at application startup for this exercise; production deployments should use versioned Alembic migrations.

Deletion first tombstones a document to stop new work, then performs idempotent ML deletion and removes local records. PostgreSQL cascades remove jobs, sessions, and messages.

## Tests

The suite covers input validation, persisted upload failures, concurrent idempotent replay, failed-state queryability, cursor pagination, every declared state transition, and the complete upload-to-chat workflow. During the full pipeline test, the mock returns one `500` and then one `429`; the test verifies both responses occurred, the durable worker retried to `COMPLETED`, SSE history was persisted, ML concurrency never exceeded ten, and deletion cascaded.

## Multi-document sessions

To support multiple documents per session, replace `chat_sessions.document_id` with a `session_documents` join table. The chat request would resolve all completed documents, pass their ML identifiers to a multi-index retrieval endpoint, and record the cited document IDs on each assistant message.