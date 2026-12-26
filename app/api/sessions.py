import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.common import decode_cursor, encode_cursor
from app.database import SessionFactory, get_session
from app.ml_client import MLClient
from app.models import (
    ChatSession,
    Document,
    DocumentStatus,
    Message,
    MessageRole,
    MessageStatus,
)

router = APIRouter(prefix="/sessions", tags=["sessions"])


class SessionCreate(BaseModel):
    document_id: uuid.UUID


class QuestionCreate(BaseModel):
    question: str = Field(min_length=1, max_length=20_000)


@router.post("", status_code=201)
async def create_session(
    body: SessionCreate, session: AsyncSession = Depends(get_session)
) -> dict:
    document = await session.scalar(
        select(Document).where(Document.id == body.document_id, Document.deleted_at.is_(None))
    )
    if document is None:
        raise HTTPException(404, "Document not found")
    chat_session = ChatSession(document_id=document.id)
    session.add(chat_session)
    await session.commit()
    await session.refresh(chat_session)
    return {
        "id": str(chat_session.id),
        "document_id": str(chat_session.document_id),
        "created_at": chat_session.created_at,
    }


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@router.post("/{session_id}/messages")
async def send_message(
    session_id: uuid.UUID,
    body: QuestionCreate,
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    row = (
        await session.execute(
            select(ChatSession, Document)
            .join(Document, ChatSession.document_id == Document.id)
            .where(ChatSession.id == session_id, Document.deleted_at.is_(None))
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(404, "Session not found")
    chat_session, document = row
    if document.status != DocumentStatus.COMPLETED:
        raise HTTPException(422, "Document processing is not complete")

    user_created_at = datetime.now(UTC)
    user_message = Message(
        session_id=chat_session.id,
        role=MessageRole.USER,
        status=MessageStatus.COMPLETED,
        content=body.question,
        created_at=user_created_at,
    )
    assistant_message = Message(
        session_id=chat_session.id,
        role=MessageRole.ASSISTANT,
        status=MessageStatus.STREAMING,
        content="",
        created_at=user_created_at + timedelta(microseconds=1),
    )
    session.add_all([user_message, assistant_message])
    await session.commit()
    await session.refresh(assistant_message)

    async def stream():
        chunks: list[str] = []
        try:
            async for token in MLClient().chat(document.ml_document_id or "", body.question):
                chunks.append(token)
                yield _sse("token", {"text": token})
            async with SessionFactory() as write_session:
                stored = await write_session.get(Message, assistant_message.id)
                if stored is not None:
                    stored.content = "".join(chunks)
                    stored.status = MessageStatus.COMPLETED
                    await write_session.commit()
            yield _sse("done", {"message_id": str(assistant_message.id)})
        except asyncio.CancelledError:
            await _store_failed_answer(assistant_message.id, chunks)
            raise
        except Exception as exc:
            await _store_failed_answer(assistant_message.id, chunks)
            yield _sse("error", {"code": "ML_STREAM_FAILED", "message": str(exc)})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _store_failed_answer(message_id: uuid.UUID, chunks: list[str]) -> None:
    async with SessionFactory() as session:
        message = await session.get(Message, message_id)
        if message is not None:
            message.content = "".join(chunks)
            message.status = MessageStatus.FAILED
            await session.commit()


@router.get("/{session_id}/messages")
async def list_messages(
    session_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> dict:
    exists = await session.scalar(select(ChatSession.id).where(ChatSession.id == session_id))
    if exists is None:
        raise HTTPException(404, "Session not found")
    query = select(Message).where(Message.session_id == session_id)
    if cursor:
        try:
            created_at, item_id = decode_cursor(cursor)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        query = query.where(
            or_(
                Message.created_at > created_at,
                and_(Message.created_at == created_at, Message.id > item_id),
            )
        )
    messages = list(
        (
            await session.scalars(
                query.order_by(Message.created_at, Message.id).limit(limit + 1)
            )
        ).all()
    )
    has_more = len(messages) > limit
    messages = messages[:limit]
    next_cursor = None
    if has_more and messages:
        next_cursor = encode_cursor(messages[-1].created_at, messages[-1].id)
    return {
        "items": [
            {
                "id": str(message.id),
                "role": message.role.value,
                "status": message.status.value,
                "content": message.content,
                "created_at": message.created_at,
            }
            for message in messages
        ],
        "next_cursor": next_cursor,
    }
