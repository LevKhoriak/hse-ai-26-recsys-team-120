"""Service statistics."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from recsys.api.db import get_session
from recsys.api.schemas import StatsResponse
from recsys.api.service import get_stats

router = APIRouter(tags=["stats"])


@router.get("/stats")
def read_stats(
    session: Annotated[Session, Depends(get_session)],
) -> StatsResponse:
    """Сколько было запросов и как быстро отвечает модель."""
    return get_stats(session)
