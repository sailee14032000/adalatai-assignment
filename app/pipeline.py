import asyncio
import random
import socket
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select, update

from app.concurrency import ml_concurrency_slot
from app.config import get_settings
from app.database import SessionFactory
from app.ml_client import MLClient, MLServiceError
from app.models import (
    Document,
    DocumentStatus,
    JobStatus,
    PipelineJob,
    PipelineStage,
)
from app.state_machine import ensure_transition

START_STATUS = {
    PipelineStage.OCR: DocumentStatus.OCR_IN_PROGRESS,
    PipelineStage.INDEXING: DocumentStatus.INDEXING_IN_PROGRESS,
    PipelineStage.SUMMARIZATION: DocumentStatus.SUMMARIZING,
}
SUCCESS_STATUS = {
    PipelineStage.OCR: DocumentStatus.OCR_COMPLETED,
    PipelineStage.INDEXING: DocumentStatus.INDEXING_COMPLETED,
    PipelineStage.SUMMARIZATION: DocumentStatus.COMPLETED,
}
FAILURE_STATUS = {
    PipelineStage.OCR: DocumentStatus.OCR_FAILED,
    PipelineStage.INDEXING: DocumentStatus.INDEXING_FAILED,
    PipelineStage.SUMMARIZATION: DocumentStatus.SUMMARY_FAILED,
}
NEXT_STAGE = {
    PipelineStage.OCR: PipelineStage.INDEXING,
    PipelineStage.INDEXING: PipelineStage.SUMMARIZATION,
}


async def claim_job(worker_id: str) -> uuid.UUID | None:
    settings = get_settings()
    now = datetime.now(UTC)
    async with SessionFactory() as session, session.begin():
        await session.execute(
            update(PipelineJob)
            .where(
                PipelineJob.status == JobStatus.RUNNING,
                PipelineJob.lease_expires_at < now,
            )
            .values(status=JobStatus.RETRY, lease_owner=None, lease_expires_at=None)
        )
        job = await session.scalar(
            select(PipelineJob)
            .where(
                PipelineJob.status.in_([JobStatus.PENDING, JobStatus.RETRY]),
                PipelineJob.next_attempt_at <= now,
            )
            .order_by(PipelineJob.next_attempt_at, PipelineJob.created_at)
            .with_for_update(skip_locked=True)
            .limit(1)
        )
        if job is None:
            return None
        job.status = JobStatus.RUNNING
        job.attempts += 1
        job.lease_owner = worker_id
        job.lease_expires_at = now + timedelta(seconds=settings.job_lease_seconds)
        return job.id


async def _begin_stage(job_id: uuid.UUID) -> tuple[PipelineStage, Document] | None:
    async with SessionFactory() as session, session.begin():
        job = await session.scalar(
            select(PipelineJob).where(PipelineJob.id == job_id).with_for_update()
        )
        if job is None or job.status != JobStatus.RUNNING:
            return None
        document = await session.scalar(
            select(Document).where(Document.id == job.document_id).with_for_update()
        )
        if document is None or document.deleted_at is not None:
            job.status = JobStatus.FAILED
            job.last_error = "Document was deleted"
            return None
        target = START_STATUS[job.stage]
        if document.status != target:
            ensure_transition(document.status, target)
            document.status = target
        return job.stage, document


async def _call_stage(stage: PipelineStage, document: Document) -> dict:
    client = MLClient()
    key = f"{document.id}:{stage.value}"
    async with ml_concurrency_slot():
        if stage == PipelineStage.OCR:
            return await client.ocr(document.file_path, key)
        if stage == PipelineStage.INDEXING:
            return await client.index(document.ml_document_id or "", document.ocr_text or "", key)
        return await client.summarize(
            document.ml_document_id or "", document.ocr_text or "", key
        )


async def _complete_stage(job_id: uuid.UUID, output: dict) -> None:
    async with SessionFactory() as session, session.begin():
        job = await session.scalar(
            select(PipelineJob).where(PipelineJob.id == job_id).with_for_update()
        )
        if job is None or job.status != JobStatus.RUNNING:
            return
        document = await session.scalar(
            select(Document).where(Document.id == job.document_id).with_for_update()
        )
        if document is None or document.deleted_at is not None:
            job.status = JobStatus.FAILED
            return

        if job.stage == PipelineStage.OCR:
            document.ocr_text = str(output["text"])
            document.ml_document_id = str(output["document_id"])
        elif job.stage == PipelineStage.INDEXING:
            document.index_metadata = output
        else:
            document.summary = str(output["summary"])

        target = SUCCESS_STATUS[job.stage]
        ensure_transition(document.status, target)
        document.status = target
        document.processing_error = None
        job.status = JobStatus.SUCCEEDED
        job.lease_owner = None
        job.lease_expires_at = None

        if next_stage := NEXT_STAGE.get(job.stage):
            session.add(PipelineJob(document_id=document.id, stage=next_stage))


async def _fail_stage(job_id: uuid.UUID, error: MLServiceError) -> None:
    settings = get_settings()
    async with SessionFactory() as session, session.begin():
        job = await session.scalar(
            select(PipelineJob).where(PipelineJob.id == job_id).with_for_update()
        )
        if job is None:
            return
        document = await session.scalar(
            select(Document).where(Document.id == job.document_id).with_for_update()
        )
        job.last_error = str(error)
        job.lease_owner = None
        job.lease_expires_at = None
        if error.retryable and job.attempts < settings.ml_max_attempts:
            delay = min(2 ** (job.attempts - 1), 16) + random.uniform(0, 0.25)
            job.status = JobStatus.RETRY
            job.next_attempt_at = datetime.now(UTC) + timedelta(seconds=delay)
            return
        job.status = JobStatus.FAILED
        if document is not None:
            document.status = FAILURE_STATUS[job.stage]
            prefix = "timeout: " if error.timeout else ""
            document.processing_error = f"{prefix}{error}"


async def process_job(job_id: uuid.UUID) -> None:
    stage_and_document = await _begin_stage(job_id)
    if stage_and_document is None:
        return
    stage, document = stage_and_document
    try:
        output = await _call_stage(stage, document)
    except MLServiceError as error:
        await _fail_stage(job_id, error)
    except Exception as error:
        await _fail_stage(job_id, MLServiceError(str(error), retryable=False))
    else:
        await _complete_stage(job_id, output)


async def run_worker() -> None:
    settings = get_settings()
    worker_id = f"{socket.gethostname()}:{uuid.uuid4()}"
    active: set[asyncio.Task[None]] = set()
    while True:
        active = {task for task in active if not task.done()}
        if len(active) < 10 and (job_id := await claim_job(worker_id)) is not None:
            task = asyncio.create_task(process_job(job_id))
            active.add(task)
            continue
        await asyncio.sleep(settings.worker_poll_seconds)
