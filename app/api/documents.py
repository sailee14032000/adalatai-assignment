import asyncio
import os
import uuid
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile
from pypdf import PdfReader
from sqlalchemy import and_, delete, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.common import decode_cursor, encode_cursor
from app.config import get_settings
from app.database import SessionFactory, get_session
from app.ml_client import MLClient, MLServiceError
from app.models import Document, DocumentStatus, PipelineJob, PipelineStage

router = APIRouter(prefix="/documents", tags=["documents"])

OCR_DONE = {
    DocumentStatus.OCR_COMPLETED,
    DocumentStatus.INDEXING_IN_PROGRESS,
    DocumentStatus.INDEXING_COMPLETED,
    DocumentStatus.SUMMARIZING,
    DocumentStatus.COMPLETED,
    DocumentStatus.INDEXING_FAILED,
    DocumentStatus.SUMMARY_FAILED,
}


def document_json(document: Document) -> dict:
    return {
        "id": str(document.id),
        "filename": document.filename,
        "content_type": document.content_type,
        "size_bytes": document.size_bytes,
        "page_count": document.page_count,
        "status": document.status.value,
        "processing_error": document.processing_error,
        "index_metadata": document.index_metadata,
        "summary": document.summary,
        "created_at": document.created_at,
        "updated_at": document.updated_at,
    }


async def _wait_for_ocr(document_id: uuid.UUID) -> Document:
    while True:
        async with SessionFactory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                raise HTTPException(404, "Document no longer exists")
            if document.status in OCR_DONE:
                return document
            if document.status in {DocumentStatus.UPLOAD_FAILED, DocumentStatus.OCR_FAILED}:
                code = 504 if (document.processing_error or "").startswith("timeout:") else 502
                raise HTTPException(code, document.processing_error or "OCR failed")
        await asyncio.sleep(0.1)


@router.post("/ocr", status_code=201)
async def upload_and_ocr(
    file: UploadFile | None = File(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
) -> dict:
    settings = get_settings()
    if file is None:
        raise HTTPException(400, "A PDF file is required")
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(413, "PDF exceeds the 20 MB limit")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(400, "File is not a PDF")
    try:
        page_count = len(PdfReader(BytesIO(content)).pages)
    except Exception as exc:
        raise HTTPException(400, "File is not a valid PDF") from exc
    if page_count > settings.max_pdf_pages:
        raise HTTPException(422, "PDF exceeds the 100 page limit")

    document_id = uuid.uuid4()
    upload_dir = Path(settings.upload_dir)
    file_path = upload_dir / f"{document_id}.pdf"
    existing_id: uuid.UUID | None = None
    existing_deleted = False
    upload_error: str | None = None
    file_written = False
    try:
        async with session.begin():
            if idempotency_key:
                await session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
                    {"key": idempotency_key},
                )
                existing = await session.scalar(
                    select(Document).where(Document.idempotency_key == idempotency_key)
                )
                if existing is not None:
                    existing_id = existing.id
                    existing_deleted = existing.deleted_at is not None

            if existing_id is None:
                document = Document(
                    id=document_id,
                    filename=file.filename or "document.pdf",
                    content_type="application/pdf",
                    size_bytes=len(content),
                    page_count=page_count,
                    file_path=str(file_path),
                    status=DocumentStatus.UPLOADING,
                    idempotency_key=idempotency_key,
                )
                session.add(document)
                try:
                    upload_dir.mkdir(parents=True, exist_ok=True)
                    file_path.write_bytes(content)
                    file_written = True
                except OSError as exc:
                    upload_error = f"Unable to store uploaded PDF: {exc}"
                    document.status = DocumentStatus.UPLOAD_FAILED
                    document.processing_error = upload_error
                else:
                    session.add(PipelineJob(document_id=document_id, stage=PipelineStage.OCR))
    except Exception:
        if file_written:
            file_path.unlink(missing_ok=True)
        raise

    if existing_id is not None:
        if existing_deleted:
            raise HTTPException(409, "Idempotency key belongs to a deleted document")
        return document_json(await _wait_for_ocr(existing_id))
    if upload_error is not None:
        raise HTTPException(
            500,
            {"message": upload_error, "document_id": str(document_id)},
        )
    return document_json(await _wait_for_ocr(document_id))


@router.get("/{document_id}")
async def get_document(
    document_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> dict:
    document = await session.scalar(
        select(Document).where(Document.id == document_id, Document.deleted_at.is_(None))
    )
    if document is None:
        raise HTTPException(404, "Document not found")
    return document_json(document)


@router.get("")
async def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    cursor: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> dict:
    query = select(Document).where(Document.deleted_at.is_(None))
    if cursor:
        try:
            created_at, item_id = decode_cursor(cursor)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        query = query.where(
            or_(
                Document.created_at < created_at,
                and_(Document.created_at == created_at, Document.id < item_id),
            )
        )
    documents = list(
        (
            await session.scalars(
                query.order_by(Document.created_at.desc(), Document.id.desc()).limit(limit + 1)
            )
        ).all()
    )
    has_more = len(documents) > limit
    documents = documents[:limit]
    next_cursor = None
    if has_more and documents:
        next_cursor = encode_cursor(documents[-1].created_at, documents[-1].id)
    return {"items": [document_json(item) for item in documents], "next_cursor": next_cursor}


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: uuid.UUID, session: AsyncSession = Depends(get_session)
) -> None:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(404, "Document not found")
    if document.deleted_at is None:
        document.deleted_at = datetime.now(UTC)
        await session.commit()
    if document.ml_document_id:
        try:
            await MLClient().delete(document.ml_document_id)
        except MLServiceError as exc:
            raise HTTPException(502, str(exc)) from exc
    try:
        os.remove(document.file_path)
    except (FileNotFoundError, NotADirectoryError):
        pass
    await session.execute(delete(Document).where(Document.id == document_id))
    await session.commit()
