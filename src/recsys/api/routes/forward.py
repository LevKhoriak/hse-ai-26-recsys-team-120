"""Model predictions."""

from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from recsys.api.db import Prediction, get_session
from recsys.api.schemas import ForwardRequest, ForwardResponse
from recsys.api.service import MODEL_NAME, get_model, recommend
from recsys.model_selection import CandidateRanker

router = APIRouter(tags=["forward"])


@router.post("/forward")
def forward(
    request: ForwardRequest,
    model: Annotated[CandidateRanker, Depends(get_model)],
    session: Annotated[Session, Depends(get_session)],
) -> ForwardResponse:
    """Рекомендует k товаров по истории пользователя."""
    start = perf_counter()
    items = recommend(model, request.history, request.k)
    duration_ms = (perf_counter() - start) * 1000

    prediction = Prediction(
        model=MODEL_NAME,
        history=request.history,
        items=items,
        duration_ms=duration_ms,
    )
    session.add(prediction)
    session.commit()

    return ForwardResponse(items=items)
