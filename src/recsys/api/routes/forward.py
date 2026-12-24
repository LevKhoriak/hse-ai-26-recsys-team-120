"""Model predictions."""

from typing import Annotated

from fastapi import APIRouter, Depends

from recsys.api.schemas import ForwardRequest, ForwardResponse
from recsys.api.service import get_model, recommend
from recsys.model_selection import CandidateRanker

router = APIRouter(tags=["forward"])


@router.post("/forward")
def forward(
    request: ForwardRequest,
    model: Annotated[CandidateRanker, Depends(get_model)],
) -> ForwardResponse:
    """Рекомендует k товаров по истории пользователя."""
    items = recommend(model, request.history, request.k)
    return ForwardResponse(items=items)
