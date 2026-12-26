import asyncio
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import get_settings

_LOCK_NAMESPACE = 0x4D4C
_limiter_engine = create_async_engine(
    get_settings().database_url,
    pool_size=10,
    max_overflow=0,
    pool_pre_ping=True,
)


@asynccontextmanager
async def ml_concurrency_slot() -> AsyncIterator[None]:
    while True:
        for slot in range(10):
            connection = await _limiter_engine.connect()
            acquired = bool(
                await connection.scalar(
                    text("SELECT pg_try_advisory_lock(:namespace, :slot)"),
                    {"namespace": _LOCK_NAMESPACE, "slot": slot},
                )
            )
            if acquired:
                try:
                    yield
                finally:
                    await connection.execute(
                        text("SELECT pg_advisory_unlock(:namespace, :slot)"),
                        {"namespace": _LOCK_NAMESPACE, "slot": slot},
                    )
                    await connection.close()
                return
            await connection.close()
        await asyncio.sleep(0.05)
