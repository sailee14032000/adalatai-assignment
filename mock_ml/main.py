import asyncio
import hashlib
import json
import uuid
from collections import Counter, defaultdict
from collections.abc import AsyncIterator

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="Mock ML Service")

documents: dict[str, dict] = {}
idempotent_results: dict[str, dict] = {}
failure_sequences: dict[str, list[int]] = defaultdict(list)
status_counts: Counter[int] = Counter()
active_requests = 0
max_active_requests = 0
state_lock = asyncio.Lock()


class TextRequest(BaseModel):
    document_id: str
    text: str


class ChatRequest(BaseModel):
    document_id: str
    question: str


class ControlRequest(BaseModel):
    stage: str
    responses: list[int]


async def begin_request(stage: str) -> None:
    global active_requests, max_active_requests
    async with state_lock:
        active_requests += 1
        max_active_requests = max(max_active_requests, active_requests)
    await asyncio.sleep(0.05)


async def inject_failure(stage: str) -> None:
    async with state_lock:
        if failure_sequences[stage]:
            status = failure_sequences[stage].pop(0)
            status_counts[status] += 1
            if status != 200:
                raise HTTPException(status, f"Injected {stage} failure")


async def end_request() -> None:
    global active_requests
    async with state_lock:
        active_requests -= 1


@app.post("/ocr")
async def ocr(
    file: UploadFile = File(...), idempotency_key: str = Header(alias="Idempotency-Key")
) -> dict:
    if idempotency_key in idempotent_results:
        return idempotent_results[idempotency_key]
    await begin_request("ocr")
    try:
        await inject_failure("ocr")
        content = await file.read()
        document_id = str(uuid.uuid4())
        result = {
            "document_id": document_id,
            "text": f"Mock OCR text for {file.filename}; sha256={hashlib.sha256(content).hexdigest()}",
        }
        documents[document_id] = {"text": result["text"]}
        idempotent_results[idempotency_key] = result
        return result
    finally:
        await end_request()


@app.post("/index")
async def index(
    body: TextRequest, idempotency_key: str = Header(alias="Idempotency-Key")
) -> dict:
    if idempotency_key in idempotent_results:
        return idempotent_results[idempotency_key]
    await begin_request("index")
    try:
        await inject_failure("index")
        if body.document_id not in documents:
            raise HTTPException(404, "Document not found")
        result = {"index_id": str(uuid.uuid4()), "chunk_count": 1}
        documents[body.document_id]["index"] = result
        idempotent_results[idempotency_key] = result
        return result
    finally:
        await end_request()


@app.post("/summarize")
async def summarize(
    body: TextRequest, idempotency_key: str = Header(alias="Idempotency-Key")
) -> dict:
    if idempotency_key in idempotent_results:
        return idempotent_results[idempotency_key]
    await begin_request("summarize")
    try:
        await inject_failure("summarize")
        if body.document_id not in documents:
            raise HTTPException(404, "Document not found")
        result = {"summary": f"Summary of: {body.text[:120]}"}
        documents[body.document_id]["summary"] = result["summary"]
        idempotent_results[idempotency_key] = result
        return result
    finally:
        await end_request()


@app.post("/chat")
async def chat(body: ChatRequest) -> StreamingResponse:
    if body.document_id not in documents:
        raise HTTPException(404, "Document not found")

    async def tokens() -> AsyncIterator[str]:
        answer = f"Answer based on the document: {body.question}"
        for word in answer.split(" "):
            yield json.dumps({"token": word + " "}) + "\n"
            await asyncio.sleep(0.01)

    return StreamingResponse(tokens(), media_type="application/x-ndjson")


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str) -> dict:
    documents.pop(document_id, None)
    return {"deleted": True}


@app.post("/test/control")
async def set_control(body: ControlRequest) -> dict:
    failure_sequences[body.stage] = list(body.responses)
    return {"configured": True}


@app.post("/test/reset")
async def reset() -> dict:
    global max_active_requests
    failure_sequences.clear()
    status_counts.clear()
    documents.clear()
    idempotent_results.clear()
    max_active_requests = active_requests
    return {"reset": True}


@app.get("/test/stats")
async def stats() -> dict:
    return {
        "active_requests": active_requests,
        "max_active_requests": max_active_requests,
        "status_counts": dict(status_counts),
        "document_count": len(documents),
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
