from app.rag.route import classify_subtask, detect_mode, extract_filters, parse_chapter_ref


def test_detect_mode_by_book_binding():
    assert detect_mode(None) == "discover"
    assert detect_mode(7) == "companion"


def test_parse_chapter_ref_arabic_and_chinese():
    assert parse_chapter_ref("西游记第20回主角干了啥") == {"chapter_no": 20, "chapter_label": "回", "raw": "第20回"}
    assert parse_chapter_ref("第二十回讲了什么")["chapter_no"] == 20
    assert parse_chapter_ref("第一百零三章")["chapter_no"] == 103
    # 逐位简写（Gutenberg 文本里第 27 回写作“第二七回”）
    assert parse_chapter_ref("第二七回 尸魔三戏唐三藏")["chapter_no"] == 27
    assert parse_chapter_ref("第三〇回讲了什么")["chapter_no"] == 30
    assert parse_chapter_ref("第一一回")["chapter_no"] == 11
    assert parse_chapter_ref("这本书讲了什么") is None


def test_extract_filters():
    f = extract_filters("想找本不烧脑的科幻短篇")
    assert f == {"genre": ["科幻"], "length_class": "短篇", "difficulty": "入门"}


def test_classify_subtask():
    assert classify_subtask("西游记和三国演义哪本更适合小学生", "discover") == "compare"
    assert classify_subtask("有没有讲唐僧取经的书", "discover") == "topic_explore"
    assert classify_subtask("想找本小说打发时间，科幻、短篇", "discover") == "condition_search"
    assert classify_subtask("这版多少钱", "companion") == "fact_query"
    assert classify_subtask("看完这本，有没有类似的", "companion") == "cross_recommend"
    assert classify_subtask("第20回主角干了啥", "companion") == "content_understanding"
