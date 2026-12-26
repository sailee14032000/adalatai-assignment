import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import httpx
from pypdf import PdfWriter

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
UPLOAD_FAILURE_API_BASE_URL = os.getenv(
    "UPLOAD_FAILURE_API_BASE_URL", "http://localhost:8002"
)
MOCK_ML_BASE_URL = os.getenv("MOCK_ML_BASE_URL", "http://localhost:8001")


def make_pdf() -> bytes:
    output = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.write(output)
    return output.getvalue()


def make_pdf_with_pages(page_count: int) -> bytes:
    output = BytesIO()
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)
    writer.write(output)
    return output.getvalue()


def wait_for_completion(client: httpx.Client, document_id: str) -> dict:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/documents/{document_id}")
        response.raise_for_status()
        document = response.json()
        if document["status"] == "COMPLETED":
            return document
        if document["status"].endswith("_FAILED"):
            raise AssertionError(f"Pipeline failed: {document}")
        time.sleep(0.2)
    raise AssertionError("Pipeline did not complete before the test deadline")


def wait_for_terminal_status(client: httpx.Client, document_id: str) -> dict:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/documents/{document_id}")
        response.raise_for_status()
        document = response.json()
        if document["status"] == "COMPLETED" or document["status"].endswith("_FAILED"):
            return document
        time.sleep(0.1)
    raise AssertionError("Document did not reach a terminal status")


def upload_pdf(client: httpx.Client, key: str | None = None) -> httpx.Response:
    headers = {"Idempotency-Key": key} if key else None
    return client.post(
        "/api/v1/documents/ocr",
        files={"file": ("contract.pdf", make_pdf(), "application/pdf")},
        headers=headers,
    )


def test_upload_validation_status_codes() -> None:
    with httpx.Client(base_url=API_BASE_URL, timeout=30) as client:
        assert client.post("/api/v1/documents/ocr").status_code == 400
        invalid = client.post(
            "/api/v1/documents/ocr",
            files={"file": ("not-a-pdf.txt", b"plain text", "text/plain")},
        )
        assert invalid.status_code == 400

        oversized = client.post(
            "/api/v1/documents/ocr",
            files={"file": ("large.pdf", b"%PDF-" + b"0" * (20 * 1024 * 1024), "application/pdf")},
        )
        assert oversized.status_code == 413

        too_many_pages = client.post(
            "/api/v1/documents/ocr",
            files={"file": ("long.pdf", make_pdf_with_pages(101), "application/pdf")},
        )
        assert too_many_pages.status_code == 422


def test_upload_failure_is_persisted_and_queryable() -> None:
    with httpx.Client(base_url=UPLOAD_FAILURE_API_BASE_URL, timeout=30) as client:
        response = upload_pdf(client, f"upload-failure-{uuid.uuid4()}")
        assert response.status_code == 500
        document_id = response.json()["detail"]["document_id"]

    with httpx.Client(base_url=API_BASE_URL, timeout=30) as client:
        document = client.get(f"/api/v1/documents/{document_id}")
        document.raise_for_status()
        assert document.json()["status"] == "UPLOAD_FAILED"
        assert "Unable to store uploaded PDF" in document.json()["processing_error"]
        client.delete(f"/api/v1/documents/{document_id}").raise_for_status()


def test_concurrent_idempotent_uploads_return_one_document() -> None:
    idempotency_key = f"concurrent-upload-{uuid.uuid4()}"

    def send_upload() -> httpx.Response:
        with httpx.Client(base_url=API_BASE_URL, timeout=90) as client:
            return upload_pdf(client, idempotency_key)

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(executor.map(lambda _: send_upload(), range(2)))

    assert [response.status_code for response in responses] == [201, 201]
    document_ids = {response.json()["id"] for response in responses}
    assert len(document_ids) == 1

    with httpx.Client(base_url=API_BASE_URL, timeout=30) as client:
        client.delete(f"/api/v1/documents/{document_ids.pop()}").raise_for_status()


def test_failed_document_remains_queryable() -> None:
    with httpx.Client(base_url=MOCK_ML_BASE_URL, timeout=10) as mock:
        mock.post("/test/reset").raise_for_status()
        mock.post(
            "/test/control", json={"stage": "summarize", "responses": [400]}
        ).raise_for_status()

    with httpx.Client(base_url=API_BASE_URL, timeout=90) as client:
        upload = upload_pdf(client, f"summary-failure-{uuid.uuid4()}")
        upload.raise_for_status()
        failed = wait_for_terminal_status(client, upload.json()["id"])
        assert failed["status"] == "SUMMARY_FAILED"
        assert "400" in failed["processing_error"]
        client.delete(f"/api/v1/documents/{failed['id']}").raise_for_status()


def test_document_cursor_pagination_is_newest_first() -> None:
    document_ids: list[str] = []
    with httpx.Client(base_url=API_BASE_URL, timeout=90) as client:
        for _ in range(3):
            response = upload_pdf(client, f"pagination-{uuid.uuid4()}")
            response.raise_for_status()
            document_ids.append(response.json()["id"])

        first_page = client.get("/api/v1/documents", params={"limit": 2}).json()
        assert len(first_page["items"]) == 2
        assert first_page["next_cursor"]
        second_page = client.get(
            "/api/v1/documents",
            params={"limit": 2, "cursor": first_page["next_cursor"]},
        ).json()
        first_ids = {item["id"] for item in first_page["items"]}
        second_ids = {item["id"] for item in second_page["items"]}
        assert first_ids.isdisjoint(second_ids)
        assert first_page["items"][0]["created_at"] >= first_page["items"][1]["created_at"]

        for document_id in document_ids:
            client.delete(f"/api/v1/documents/{document_id}").raise_for_status()


def test_full_pipeline_recovers_from_ml_error_and_rate_limit() -> None:
    with httpx.Client(base_url=MOCK_ML_BASE_URL, timeout=10) as mock:
        mock.post("/test/reset").raise_for_status()
        mock.post(
            "/test/control",
            json={"stage": "index", "responses": [500, 429]},
        ).raise_for_status()

    with httpx.Client(base_url=API_BASE_URL, timeout=90) as client:
        upload = client.post(
            "/api/v1/documents/ocr",
            files={"file": ("contract.pdf", make_pdf(), "application/pdf")},
            headers={"Idempotency-Key": f"integration-contract-{uuid.uuid4()}"},
        )
        upload.raise_for_status()
        uploaded = upload.json()
        assert uploaded["status"] not in {"UPLOADING", "OCR_IN_PROGRESS"}

        document = wait_for_completion(client, uploaded["id"])
        assert document["summary"]
        assert document["index_metadata"]["chunk_count"] == 1

        chat_session = client.post(
            "/api/v1/sessions", json={"document_id": document["id"]}
        )
        chat_session.raise_for_status()
        session_id = chat_session.json()["id"]

        events: list[str] = []
        answer_chunks: list[str] = []
        with client.stream(
            "POST",
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "What are the termination clauses?"},
        ) as response:
            response.raise_for_status()
            assert response.headers["content-type"].startswith("text/event-stream")
            current_event = ""
            for line in response.iter_lines():
                if line.startswith("event: "):
                    current_event = line.removeprefix("event: ")
                    events.append(current_event)
                elif line.startswith("data: ") and current_event == "token":
                    answer_chunks.append(httpx.Response(200, content=line[6:]).json()["text"])

        assert "done" in events
        assert "termination clauses" in "".join(answer_chunks)

        history = client.get(f"/api/v1/sessions/{session_id}/messages")
        history.raise_for_status()
        messages = history.json()["items"]
        assert [message["role"] for message in messages] == ["user", "assistant"]
        assert messages[1]["status"] == "COMPLETED"
        assert messages[1]["content"] == "".join(answer_chunks)

        with httpx.Client(base_url=MOCK_ML_BASE_URL, timeout=10) as mock:
            stats = mock.get("/test/stats").json()
        assert stats["status_counts"]["500"] == 1
        assert stats["status_counts"]["429"] == 1
        assert stats["max_active_requests"] <= 10

        deletion = client.delete(f"/api/v1/documents/{document['id']}")
        assert deletion.status_code == 204
        assert client.get(f"/api/v1/documents/{document['id']}").status_code == 404
