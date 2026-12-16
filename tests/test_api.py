from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_reports_missing_providers(monkeypatch):
    for key in ("GEMINI_API_KEY", "ONEAIAPIKEY", "ONEAI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["primary_provider"] == "gemini"
    assert data["ai_configured"] is False


def test_chat_requires_provider_key(monkeypatch):
    for key in ("GEMINI_API_KEY", "ONEAIAPIKEY", "ONEAI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    response = client.post("/api/chat", json={"message": "Hello"})
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_chat_rejects_empty_message():
    response = client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_rejects_unknown_provider():
    response = client.post("/api/chat", json={"message": "Hello", "provider": "unknown"})
    assert response.status_code == 422
