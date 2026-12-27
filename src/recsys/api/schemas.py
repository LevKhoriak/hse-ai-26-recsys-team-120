"""Request and response schemas."""

from datetime import datetime

from pydantic import BaseModel, Field


class InfoResponse(BaseModel):
    name: str
    description: str
    models: list[str]


class HealthResponse(BaseModel):
    status: str


class ErrorResponse(BaseModel):
    detail: str


class ForwardRequest(BaseModel):
    history: list[str]
    k: int = Field(default=10, ge=1, le=100)


class ForwardResponse(BaseModel):
    items: list[str]


class ModelResponse(BaseModel):
    name: str
    ndcg_50: float
    is_active: bool


class HistoryResponse(BaseModel):
    id: int
    created_at: datetime
    model: str
    history: list[str]
    items: list[str]
    duration_ms: float


class StatsResponse(BaseModel):
    total: int
    p50_ms: float
    p95_ms: float
    p99_ms: float


class TokenResponse(BaseModel):
    access_token: str
    token_type: str


class DeleteResponse(BaseModel):
    deleted: int
