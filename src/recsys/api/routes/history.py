"""Saved predictions."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from recsys.api.db import get_session
from recsys.api.schemas import HistoryResponse
from recsys.api.service import get_history

router = APIRouter(tags=["history"])


@router.get("/history")
def read_history(
    session: Annotated[Session, Depends(get_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[HistoryResponse]:
    """Последние запросы к модели, новые сверху."""
    return get_history(session, limit, offset)
