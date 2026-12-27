"""Load the model and build recommendations."""

import json
from functools import cache
from pathlib import Path

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from recsys.api.db import Prediction
from recsys.api.schemas import HistoryResponse, ModelResponse, StatsResponse
from recsys.model_selection import MODELS, CandidateRanker
from recsys.settings import get_settings

MODEL_NAME = "ItemKNN"
METRICS_PATH = Path("reports/checkpoint3_fashion_metrics.json")


@cache
def load_model() -> CandidateRanker:
    path = get_settings().models_dir / MODEL_NAME / "model.parquet"
    return MODELS[MODEL_NAME].load(path)


def recommend(model: CandidateRanker, history: list[str], k: int) -> list[str]:
    candidates = model.rank(k + len(history), history=history)
    new_items = [item for item in candidates if item not in history]
    return new_items[:k]


def list_models() -> list[ModelResponse]:
    report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    result = []
    for name, metrics in report["test"].items():
        model = ModelResponse(
            name=name,
            ndcg_50=metrics["ndcg@50"],
            is_active=name == MODEL_NAME,
        )
        result.append(model)
    return result


def get_history(session: Session, limit: int, offset: int) -> list[HistoryResponse]:
    query = select(Prediction).order_by(Prediction.id.desc())
    rows = session.scalars(query.limit(limit).offset(offset))
    return [HistoryResponse.model_validate(row, from_attributes=True) for row in rows]


def get_stats(session: Session) -> StatsResponse:
    durations = [
        value
        for value in session.scalars(select(Prediction.response_ms))
        if value is not None
    ]
    if not durations:
        return StatsResponse(total=0, p50_ms=0, p95_ms=0, p99_ms=0)

    p50, p95, p99 = np.percentile(durations, [50, 95, 99])
    return StatsResponse(total=len(durations), p50_ms=p50, p95_ms=p95, p99_ms=p99)


def clear_history(session: Session) -> int:
    total = session.scalar(select(func.count(Prediction.id))) or 0
    session.execute(delete(Prediction))
    session.commit()
    return total
