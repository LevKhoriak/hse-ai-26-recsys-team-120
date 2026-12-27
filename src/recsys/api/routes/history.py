"""Saved predictions."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from recsys.api.auth import get_current_user
from recsys.api.db import get_session
from recsys.api.schemas import DeleteResponse, ErrorResponse, HistoryResponse
from recsys.api.service import clear_history, get_history

router = APIRouter(tags=["history"])


@router.get("/history")
def read_history(
    session: Annotated[Session, Depends(get_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[HistoryResponse]:
    """Последние запросы к модели, новые сверху."""
    return get_history(session, limit, offset)


@router.delete(
    "/history",
    dependencies=[Depends(get_current_user)],
    responses={
        401: {
            "model": ErrorResponse,
            "description": "Токен отсутствует, недействителен или просрочен",
            "headers": {"WWW-Authenticate": {"schema": {"type": "string"}}},
        }
    },
)
def delete_history(
    session: Annotated[Session, Depends(get_session)],
) -> DeleteResponse:
    """Удаляет всю историю. Нужен токен."""
    return DeleteResponse(deleted=clear_history(session))
