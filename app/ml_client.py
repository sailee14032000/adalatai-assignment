import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from app.config import get_settings


class MLServiceError(Exception):
    def __init__(self, message: str, *, retryable: bool, timeout: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.timeout = timeout


class MLClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.ml_base_url
        self.timeout = settings.ml_timeout_seconds

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout) as client:
                response = await client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise MLServiceError("ML service timed out", retryable=True, timeout=True) from exc
        except httpx.RequestError as exc:
            raise MLServiceError(f"ML service unavailable: {exc}", retryable=True) from exc

        if response.status_code == 429 or response.status_code >= 500:
            raise MLServiceError(
                f"ML service returned {response.status_code}: {response.text}", retryable=True
            )
        if response.is_error:
            raise MLServiceError(
                f"ML service returned {response.status_code}: {response.text}", retryable=False
            )
        return response.json()

    async def ocr(self, file_path: str, idempotency_key: str) -> dict[str, Any]:
        path = Path(file_path)
        with path.open("rb") as pdf:
            return await self._request(
                "POST",
                "/ocr",
                files={"file": (path.name, pdf, "application/pdf")},
                headers={"Idempotency-Key": idempotency_key},
            )

    async def index(self, ml_document_id: str, text: str, idempotency_key: str) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/index",
            json={"document_id": ml_document_id, "text": text},
            headers={"Idempotency-Key": idempotency_key},
        )

    async def summarize(
        self, ml_document_id: str, text: str, idempotency_key: str
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/summarize",
            json={"document_id": ml_document_id, "text": text},
            headers={"Idempotency-Key": idempotency_key},
        )

    async def delete(self, ml_document_id: str) -> None:
        await self._request("DELETE", f"/documents/{ml_document_id}")

    async def chat(self, ml_document_id: str, question: str) -> AsyncIterator[str]:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    "/chat",
                    json={"document_id": ml_document_id, "question": question},
                ) as response:
                    if response.is_error:
                        body = await response.aread()
                        raise MLServiceError(
                            f"ML chat returned {response.status_code}: {body.decode()}",
                            retryable=response.status_code >= 500,
                        )
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        payload = json.loads(line)
                        if token := payload.get("token"):
                            yield token
        except httpx.TimeoutException as exc:
            raise MLServiceError("ML chat timed out", retryable=False, timeout=True) from exc
        except httpx.RequestError as exc:
            raise MLServiceError(f"ML chat unavailable: {exc}", retryable=False) from exc
