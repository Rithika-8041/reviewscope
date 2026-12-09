"""API-level tests using FastAPI's TestClient (no server process needed)."""

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_capabilities_reports_honest_stage_status():
    body = client.get("/api/capabilities").json()
    assert body["stages"]["url_validation"] is True
    assert body["stages"]["scraping"] is True
    assert {s["id"] for s in body["sources"]} == {"steam", "generic"}
    assert body["limits"]["max_reviews"] >= body["limits"]["default_reviews"]


def test_validate_steam_url():
    res = client.post("/api/validate-url", json={"url": "https://store.steampowered.com/app/1245620/ELDEN_RING/"})
    body = res.json()
    assert res.status_code == 200
    assert body["ok"] is True and body["source"] == "steam" and body["app_id"] == 1245620


def test_validate_rejects_metadata_endpoint():
    body = client.post("/api/validate-url", json={"url": "http://169.254.169.254/latest/meta-data/"}).json()
    assert body["ok"] is False
    assert body["error_code"] == "private_address"


def test_cors_allows_configured_origin_only():
    ok = client.options(
        "/api/validate-url",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.options(
        "/api/validate-url",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in bad.headers
