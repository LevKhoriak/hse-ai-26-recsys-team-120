"""Service information."""

from fastapi import APIRouter

from recsys.api.schemas import HealthResponse, InfoResponse
from recsys.model_selection import MODELS

router = APIRouter(tags=["info"])


@router.get("/info")
def get_info() -> InfoResponse:
    """Что делает сервис и какие модели в нём есть."""

    return InfoResponse(
        name="RecSys API",
        description="Рекомендует товары Amazon Fashion по истории пользователя",
        models=list(MODELS),
    )


@router.get("/health")
def get_health() -> HealthResponse:
    """Проверка, что сервис работает."""

    return HealthResponse(status="ok")
