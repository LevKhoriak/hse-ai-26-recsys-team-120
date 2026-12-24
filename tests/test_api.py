"""API tests: a small fake model and a temporary database."""

from collections.abc import Collection, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from recsys.api.auth import AuthSettings, get_auth_settings
from recsys.api.db import Base, get_session
from recsys.api.main import app
from recsys.api.service import get_model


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
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_info(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert "ItemKNN" in response.json()["models"]


def test_forward_skips_known_items_and_saves_history(client: TestClient) -> None:
    response = client.post("/forward", json={"history": ["A"], "k": 2})
    assert response.status_code == 200
    assert response.json() == {"items": ["B", "C"]}

    history = client.get("/history").json()
    assert len(history) == 1
    assert history[0]["items"] == ["B", "C"]
    assert client.get("/stats").json()["total"] == 1


def test_forward_rejects_wrong_k(client: TestClient) -> None:
    response = client.post("/forward", json={"history": [], "k": 500})
    assert response.status_code == 422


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
