"""CORS lets only the published dashboard origin call the API from a browser."""

from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app

PAGES = "https://rishi799.github.io"
OTHER = "https://evil.example.com"


def _preflight(client: TestClient, origin: str):
    return client.options(
        "/predict",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )


def test_preflight_from_dashboard_origin_is_allowed():
    client = TestClient(app)
    response = _preflight(client, PAGES)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == PAGES
    assert "POST" in response.headers["access-control-allow-methods"]


def test_preflight_from_other_origin_is_rejected():
    client = TestClient(app)
    response = _preflight(client, OTHER)
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_simple_request_gets_cors_header_only_for_allowed_origin():
    client = TestClient(app)
    allowed = client.get("/health", headers={"Origin": PAGES})
    denied = client.get("/health", headers={"Origin": OTHER})
    assert allowed.headers.get("access-control-allow-origin") == PAGES
    assert "access-control-allow-origin" not in denied.headers


def test_requests_without_origin_are_unchanged():
    response = TestClient(app).get("/health")
    assert "access-control-allow-origin" not in response.headers


def test_preflight_is_not_counted_in_request_metrics():
    client = TestClient(app)
    _preflight(client, PAGES)
    assert 'method="OPTIONS"' not in client.get("/metrics").text


def test_allowed_origins_come_from_environment(monkeypatch):
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    assert main.cors_allowed_origins() == [PAGES]
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://a.example/, https://b.example ,*,")
    assert main.cors_allowed_origins() == ["https://a.example", "https://b.example"]
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "")
    assert main.cors_allowed_origins() == []
