"""API tests: a small fake model and a temporary database."""

from collections.abc import Collection, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from recsys.api import dependencies
from recsys.api.auth import AuthSettings, get_auth_settings
from recsys.api.db import Base, get_session
from recsys.api.dependencies import get_model
from recsys.api.main import app
from recsys.api.routes import forward


class FakeModel:
    def rank(self, limit: int, *, history: Collection[str]) -> list[str]:
        return ["A", "B", "C"][:limit]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    Base.metadata.create_all(engine)

    def get_test_session() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    settings = AuthSettings(
        admin_username="admin",
        admin_password="test-password",
        jwt_secret="test-secret-that-is-at-least-32-bytes",
    )
    app.dependency_overrides[get_model] = lambda: FakeModel()
    app.dependency_overrides[get_session] = get_test_session
    app.dependency_overrides[get_auth_settings] = lambda: settings
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_info(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert "ItemKNN" in response.json()["models"]


def test_health_ready(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_when_model_is_unavailable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_model() -> FakeModel:
        raise FileNotFoundError("model.parquet")

    monkeypatch.delitem(app.dependency_overrides, get_model)
    monkeypatch.setattr(dependencies, "load_model", missing_model)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "Модель недоступна"}


def test_health_without_migrated_database(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unmigrated_session() -> Iterator[Session]:
        engine = create_engine("sqlite://")
        try:
            with Session(engine) as session:
                yield session
        finally:
            engine.dispose()

    monkeypatch.setitem(app.dependency_overrides, get_session, unmigrated_session)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "База данных недоступна"}


def test_openapi_documents_errors(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "401" in paths["/auth/token"]["post"]["responses"]
    assert "401" in paths["/history"]["delete"]["responses"]
    assert "503" in paths["/health"]["get"]["responses"]


def test_forward_skips_known_items_and_saves_history(client: TestClient) -> None:
    response = client.post("/forward", json={"history": ["A"], "k": 2})
    assert response.status_code == 200
    assert response.json() == {"items": ["B", "C"]}

    history = client.get("/history").json()
    assert len(history) == 1
    assert history[0]["items"] == ["B", "C"]
    assert client.get("/stats").json()["total"] == 1


def test_stats_include_model_loading_and_prediction_commit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 0.0

    def load_model() -> FakeModel:
        nonlocal now
        now += 1
        return FakeModel()

    commit_session = Session.commit

    def commit(session: Session) -> None:
        nonlocal now
        commit_session(session)
        now += 2

    monkeypatch.setitem(app.dependency_overrides, get_model, load_model)
    monkeypatch.setattr(forward, "perf_counter", lambda: now)
    monkeypatch.setattr(Session, "commit", commit)
    assert client.post("/forward", json={"history": [], "k": 1}).status_code == 200
    assert client.get("/stats").json() == {
        "total": 1,
        "p50_ms": 3000,
        "p95_ms": 3000,
        "p99_ms": 3000,
    }


def test_forward_rejects_wrong_k(client: TestClient) -> None:
    response = client.post("/forward", json={"history": [], "k": 500})
    assert response.status_code == 422
    assert client.get("/stats").json()["total"] == 0


def test_login_rejects_wrong_password(client: TestClient) -> None:
    data = {"username": "admin", "password": "wrong"}
    assert client.post("/auth/token", data=data).status_code == 401


def test_delete_history_needs_token(client: TestClient) -> None:
    client.post("/forward", json={"history": [], "k": 1})
    assert client.delete("/history").status_code == 401

    data = {"username": "admin", "password": "test-password"}
    token = client.post("/auth/token", data=data).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    response = client.delete("/history", headers=headers)
    assert response.status_code == 200
    assert response.json() == {"deleted": 1}
    assert client.get("/history").json() == []
