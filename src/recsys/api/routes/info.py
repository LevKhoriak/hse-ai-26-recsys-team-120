"""Service information."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from recsys.api.db import Prediction, get_session
from recsys.api.dependencies import get_model
from recsys.api.schemas import ErrorResponse, HealthResponse, InfoResponse
from recsys.model_selection import MODELS

logger = logging.getLogger(__name__)
router = APIRouter(tags=["info"])


@router.get("/info")
def get_info() -> InfoResponse:
    """Что делает сервис и какие модели в нём есть."""

    return InfoResponse(
        name="RecSys API",
        description="Рекомендует товары Amazon Fashion по истории пользователя",
        models=list(MODELS),
    )


@router.get(
    "/health",
    dependencies=[Depends(get_model)],
    responses={503: {"model": ErrorResponse, "description": "Сервис не готов"}},
)
def get_health(session: Annotated[Session, Depends(get_session)]) -> HealthResponse:
    """Проверяет, что модель загружена и таблица предсказаний доступна."""
    try:
        session.execute(select(Prediction.response_ms).limit(1))
    except SQLAlchemyError as error:
        logger.exception("Prediction storage is not ready")
        raise HTTPException(status_code=503, detail="База данных недоступна") from error
    return HealthResponse(status="ok")
