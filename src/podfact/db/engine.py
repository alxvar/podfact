from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession as SQLModelAsyncSession

from podfact.config import Settings


def create_engine(settings: Settings):
    return create_async_engine(
        settings.database_url,
        echo=False,
        future=True,
    )


async def init_db(settings: Settings) -> None:
    """Create all database tables."""
    engine = create_engine(settings)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    await engine.dispose()


async def get_session(settings: Settings) -> AsyncGenerator[SQLModelAsyncSession, None]:
    """Yield an async database session."""
    engine = create_engine(settings)
    async with SQLModelAsyncSession(engine) as session:
        yield session
    await engine.dispose()
