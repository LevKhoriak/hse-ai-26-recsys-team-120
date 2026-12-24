"""Load the model and build recommendations."""

import json
from functools import cache
from pathlib import Path

from recsys.api.schemas import ModelResponse
from recsys.model_selection import MODELS, CandidateRanker
from recsys.settings import get_settings

MODEL_NAME = "ItemKNN"
METRICS_PATH = Path("reports/checkpoint3_fashion_metrics.json")


@cache
def get_model() -> CandidateRanker:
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
