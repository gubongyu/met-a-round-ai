"""/api/health/ready (BE probe 계약) + /api/health/checkpoints 미사용 표시."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.dependencies import _registration_strategy
from app.interfaces.api.v1 import health


@pytest.fixture
def make_client(monkeypatch):
    def _make(*, worker=True, model=True, database=True):
        async def fake_db():
            return database

        monkeypatch.setattr(health, "_database_ok", fake_db)
        monkeypatch.setattr(_registration_strategy, "_model", object() if model else None)
        app = FastAPI()
        app.include_router(health.router, prefix="/api")
        app.state.accepting_jobs = worker
        return TestClient(app)

    return _make


def test_ready_when_all_checks_pass(make_client):
    r = make_client().get("/api/health/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"worker": True, "model": True, "database": True}
    assert body["inference"] == {"running": 0, "waiting": 0}


@pytest.mark.parametrize("failing", ["worker", "model", "database"])
def test_not_ready_returns_503_with_failing_check(make_client, failing):
    r = make_client(**{failing: False}).get("/api/health/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["checks"][failing] is False
    assert all(v is True for k, v in body["checks"].items() if k != failing)


def test_worker_false_before_lifespan(monkeypatch):
    async def fake_db():
        return True

    monkeypatch.setattr(health, "_database_ok", fake_db)
    monkeypatch.setattr(_registration_strategy, "_model", object())
    app = FastAPI()  # lifespan 미실행 → accepting_jobs 미설정
    app.include_router(health.router, prefix="/api")
    r = TestClient(app).get("/api/health/ready")
    assert r.status_code == 503 and r.json()["checks"]["worker"] is False


async def test_database_ok_false_on_error(monkeypatch):
    class Boom:
        async def __aenter__(self):
            raise ConnectionError("db down")

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(health, "AsyncSessionFactory", lambda: Boom())
    assert await health._database_ok() is False


def test_checkpoints_marks_depth_layout_unused(make_client):
    r = make_client().get("/api/health/checkpoints")
    assert r.status_code == 200
    body = r.json()
    assert body["registration"]["modelLoaded"] is True
    for name in ("depth", "layout"):
        assert body[name]["used"] is False
        assert "fileExists" in body[name]  # 하위호환 필드 유지
    assert "strategy" in body["layout"]
