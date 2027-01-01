"""本地会话与问答日志存储（PostgreSQL 未接入前的落盘实现）。

- `{root}/sessions/{session_id}.json`：会话，含绑定的 book_id 与按轮次排列的 messages
- `{root}/answer_logs.jsonl`：每次问答一行，字段与 answer_logs 表对齐，供消融与复现
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RecordStore:
    def __init__(self, root: str | Path = "data/records"):
        self.root = Path(root)
        self.sessions_dir = self.root / "sessions"
        self.logs_path = self.root / "answer_logs.jsonl"

    # ---------- sessions ----------
    def _session_path(self, session_id: str) -> Path:
        # 不让外部传入的 session_id 左右文件路径（防目录穿越）
        key = session_id if _SAFE_SESSION_ID.match(session_id) else hashlib.sha1(session_id.encode("utf-8")).hexdigest()
        return self.sessions_dir / f"{key}.json"

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        path = self._session_path(session_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def create_session(self, session_id: str, book_id: int | None = None) -> dict[str, Any]:
        ts = now_iso()
        session: dict[str, Any] = {
            "session_id": session_id,
            "book_id": book_id,
            "turn": 0,
            "messages": [],
            "created_at": ts,
            "updated_at": ts,
        }
        self._save_session(session)
        return session

    def get_or_create_session(self, session_id: str, book_id: int | None = None) -> dict[str, Any]:
        return self.get_session(session_id) or self.create_session(session_id, book_id=book_id)

    def _save_session(self, session: dict[str, Any]) -> None:
        path = self._session_path(session["session_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(session, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    def record_turn(self, session_id: str, *, question: str, answer: str, book_id: int | None) -> dict[str, Any]:
        """追加一轮问答并更新会话绑定的当前书（book_id=None 表示解绑回发现模式）。"""
        session = self.get_or_create_session(session_id)
        session["turn"] = int(session.get("turn", 0)) + 1
        session["book_id"] = book_id
        ts = now_iso()
        session.setdefault("messages", []).extend(
            [
                {"turn": session["turn"], "role": "user", "content": question, "created_at": ts},
                {"turn": session["turn"], "role": "assistant", "content": answer, "created_at": ts},
            ]
        )
        session["updated_at"] = ts
        self._save_session(session)
        return session

    def recent_history(self, session_id: str, max_turns: int) -> list[dict[str, str]]:
        """按轮次取最近 max_turns 轮，按时间顺序返回 [{"role","content"}]。"""
        if max_turns <= 0:
            return []
        session = self.get_session(session_id)
        if not session:
            return []
        messages = session.get("messages", [])
        turns = sorted({m.get("turn", 0) for m in messages})
        keep = set(turns[-max_turns:])
        return [{"role": m["role"], "content": m["content"]} for m in messages if m.get("turn") in keep]

    # ---------- answer logs ----------
    def append_log(self, record: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.logs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def list_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.logs_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self.logs_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows[-limit:] if limit > 0 else rows
