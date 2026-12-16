import io
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health_reports_missing_providers(monkeypatch):
    for key in ("GEMINI_API_KEY", "ONEAIAPIKEY", "ONEAI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    data = client.get("/api/health").json()
    assert data["ok"] is True
    assert data["ai_configured"] is False
    assert "memory" in data["features"]


def test_chat_requires_provider_key(monkeypatch):
    for key in ("GEMINI_API_KEY", "ONEAIAPIKEY", "ONEAI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    response = client.post("/api/chat", json={"message": "Hello"})
    assert response.status_code == 503


def test_chat_rejects_empty_message():
    assert client.post("/api/chat", json={"message": ""}).status_code == 422


def test_chat_rejects_unknown_provider():
    assert client.post("/api/chat", json={"message": "Hello", "provider": "unknown"}).status_code == 422


def test_memory_roundtrip():
    sid = "test-session"
    client.delete("/api/memory", params={"session_id": sid})
    from backend.main import save_message
    save_message(sid, "user", "Remember this")
    data = client.get("/api/memory", params={"session_id": sid}).json()
    assert data["messages"][-1]["content"] == "Remember this"
    assert client.delete("/api/memory", params={"session_id": sid}).json()["ok"] is True


def test_note_create_and_delete():
    created = client.post("/api/notes", json={"title": "test", "content": "note"})
    assert created.status_code == 200
    assert client.delete(f"/api/notes/{created.json()['id']}").status_code == 200


def test_file_text_extraction():
    response = client.post("/api/files/analyze", files={"file": ("sample.txt", io.BytesIO(b"hello jarvis"), "text/plain")})
    assert response.status_code == 200
    assert response.json()["extracted_text"] == "hello jarvis"


def test_file_rejects_unsupported_extension():
    response = client.post("/api/files/analyze", files={"file": ("bad.exe", io.BytesIO(b"no"), "application/octet-stream")})
    assert response.status_code == 415
