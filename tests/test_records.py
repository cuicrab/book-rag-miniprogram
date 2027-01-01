from app.core.records import RecordStore


def test_session_turns_history_and_book_binding(tmp_path):
    store = RecordStore(tmp_path)
    session = store.get_or_create_session("s1", book_id=1)
    assert session["turn"] == 0 and session["messages"] == []

    store.record_turn("s1", question="第一问", answer="答一[1]", book_id=1)
    store.record_turn("s1", question="第二问", answer="答二", book_id=1)
    session = store.get_session("s1")
    assert session["turn"] == 2 and len(session["messages"]) == 4 and session["book_id"] == 1

    history = store.recent_history("s1", 1)
    assert history == [{"role": "user", "content": "第二问"}, {"role": "assistant", "content": "答二"}]
    history_all = store.recent_history("s1", 4)
    assert len(history_all) == 4 and history_all[0]["content"] == "第一问"
    assert store.recent_history("s1", 0) == []

    store.record_turn("s1", question="第三问", answer="答三", book_id=None)
    assert store.get_session("s1")["book_id"] is None


def test_unsafe_session_id_is_hashed_not_used_as_path(tmp_path):
    store = RecordStore(tmp_path)
    unsafe_id = "../../etc/passwd"
    store.record_turn(unsafe_id, question="q", answer="a", book_id=None)
    files = list((tmp_path / "sessions").glob("*.json"))
    assert len(files) == 1 and files[0].parent == tmp_path / "sessions"
    assert store.get_session(unsafe_id)["messages"][0]["content"] == "q"


def test_answer_logs_append_and_list(tmp_path):
    store = RecordStore(tmp_path)
    assert store.list_logs() == []
    for i in range(3):
        store.append_log({"question": f"q{i}", "answer": "a"})
    assert [x["question"] for x in store.list_logs(limit=2)] == ["q1", "q2"]
    assert len(store.list_logs(limit=10)) == 3
    assert len(store.list_logs(limit=0)) == 3
