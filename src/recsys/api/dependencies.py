"""API dependencies for prediction and readiness."""

import logging

from fastapi import HTTPException

from recsys.api.service import load_model
from recsys.model_selection import CandidateRanker

logger = logging.getLogger(__name__)


def get_model() -> CandidateRanker:
    try:
        return load_model()
    except (OSError, ValueError, KeyError) as error:
        logger.exception("Could not load recommendation model")
        raise HTTPException(status_code=503, detail="Модель недоступна") from error
