from fastapi.testclient import TestClient

from app.main import app


def test_health_and_chat_smoke():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}

        r = client.post("/api/chat", json={"query": "想找本不烧脑的科幻短篇"})
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is True  # 骨架阶段检索器为空 → 明确拒答
        assert body["mode"] == "discover" and body["subtask"] == "condition_search"

        r2 = client.post("/api/chat", json={"query": "随便聊聊", "preset": "llm_only"})
        assert r2.json()["refused"] is False

        r3 = client.post("/api/chat", json={"query": "x", "preset": "nope"})
        assert r3.status_code == 422

        s = client.post("/api/chat/stream", json={"query": "第3回讲了啥", "book_id": 1})
        assert s.status_code == 200 and '"event": "done"' in s.text
