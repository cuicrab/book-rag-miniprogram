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

        # config 覆盖：合法字段生效、空对象等同不传、未知字段被 schema 拒绝
        r4 = client.post("/api/chat", json={"query": "随便聊聊", "preset": "llm_only", "config": {"temperature": 0.2}})
        assert r4.status_code == 200
        r5 = client.post("/api/chat", json={"query": "随便聊聊", "preset": "llm_only", "config": {}})
        assert r5.status_code == 200
        r6 = client.post("/api/chat", json={"query": "x", "preset": "full", "config": {"additionalProp1": {}}})
        assert r6.status_code == 422

        # 会话多轮：book_id 省略时继承会话绑定的当前书，显式 null 解绑回发现模式
        r7 = client.post("/api/chat", json={"query": "第一回讲了啥", "session_id": "api-sess-1", "book_id": 1})
        assert r7.status_code == 200 and r7.json()["mode"] == "companion"
        rewrite7 = next(t for t in r7.json()["trace"] if t["stage"] == "rewrite")
        assert rewrite7["info"]["used_llm"] is False  # 首轮无历史，不触发改写

        r8 = client.post("/api/chat", json={"query": "接着讲", "session_id": "api-sess-1"})
        assert r8.status_code == 200 and r8.json()["mode"] == "companion"  # 继承 book_id=1
        rewrite8 = next(t for t in r8.json()["trace"] if t["stage"] == "rewrite")
        assert rewrite8["info"]["used_llm"] is True  # 带历史后触发改写

        r9 = client.post("/api/chat", json={"query": "想找本科幻短篇", "session_id": "api-sess-1", "book_id": None})
        assert r9.status_code == 200 and r9.json()["mode"] == "discover"

        records = app.state.records
        session = records.get_session("api-sess-1")
        assert session["turn"] == 3 and session["book_id"] is None and len(session["messages"]) == 6
        logs = [x for x in records.list_logs(500) if x["session_id"] == "api-sess-1"]
        assert [x["question"] for x in logs] == ["第一回讲了啥", "接着讲", "想找本科幻短篇"]
        assert logs[0]["mode"] == "companion" and logs[2]["mode"] == "discover"
        assert logs[0]["trace"] and logs[0]["candidates"][0]["stage"] == "retrieve"
        assert "prompt" in logs[0] and "raw_output" in logs[0]

        # 显式传 history：优先于会话历史，且不影响落盘
        r10 = client.post(
            "/api/chat",
            json={
                "query": "随便聊聊",
                "session_id": "api-sess-2",
                "preset": "llm_only",
                "history": [{"role": "user", "content": "上一问"}, {"role": "assistant", "content": "上一答"}],
            },
        )
        assert r10.status_code == 200
        assert records.get_session("api-sess-2")["turn"] == 1

        s = client.post("/api/chat/stream", json={"query": "第3回讲了啥", "book_id": 1})
        assert s.status_code == 200 and '"event": "done"' in s.text
