"""Request and response schemas."""

from pydantic import BaseModel, Field


class InfoResponse(BaseModel):
    name: str
    description: str
    models: list[str]


class HealthResponse(BaseModel):
    status: str


class ForwardRequest(BaseModel):
    history: list[str]
    k: int = Field(default=10, ge=1, le=100)


class ForwardResponse(BaseModel):
    items: list[str]


class ModelResponse(BaseModel):
    name: str
    ndcg_50: float
    is_active: bool
