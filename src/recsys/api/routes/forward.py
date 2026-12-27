"""Model predictions."""

from collections.abc import Callable, Coroutine
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.routing import APIRoute
from sqlalchemy import update
from sqlalchemy.orm import Session

from recsys.api.db import Prediction, get_session
from recsys.api.dependencies import get_model
from recsys.api.schemas import ErrorResponse, ForwardRequest, ForwardResponse
from recsys.api.service import MODEL_NAME, recommend
from recsys.model_selection import CandidateRanker


class TimedRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[None, None, Response]]:
        handle = super().get_route_handler()

        async def timed(request: Request) -> Response:
            request.state.started_at = perf_counter()
            return await handle(request)

        return timed


router = APIRouter(tags=["forward"], route_class=TimedRoute)


@router.post(
    "/forward",
    responses={503: {"model": ErrorResponse, "description": "Модель недоступна"}},
)
def forward(
    request: ForwardRequest,
    http_request: Request,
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
    session.flush()
    prediction_id = prediction.id
    session.commit()

    # The measurement includes the first commit, not the write of the metric itself.
    started_at: float = http_request.state.started_at
    response_ms = (perf_counter() - started_at) * 1000
    session.execute(
        update(Prediction).where(Prediction.id == prediction_id).values(
            response_ms=response_ms
        )
    )
    session.commit()

    return ForwardResponse(items=items)
