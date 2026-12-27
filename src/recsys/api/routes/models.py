"""Available models."""

from fastapi import APIRouter

from recsys.api.schemas import ModelResponse
from recsys.api.service import list_models

router = APIRouter(tags=["models"])


@router.get("/models")
def get_models() -> list[ModelResponse]:
    """Модели и их качество на тесте."""
    return list_models()
