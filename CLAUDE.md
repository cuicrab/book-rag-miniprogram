# CLAUDE.md — 项目底层约定

本文件是「基于 RAG 的在线图书智能问答小程序」的事实基准：名词、目录、接口、数据契约、技术选型与工作流都以这里和仓库代码为准。**写代码、写文档、回答问题前先对照本文件；与代码不一致时以代码为准，并同步修正本文件。**

- 仓库：https://github.com/cuicrab/book-rag-miniprogram （分支 `main`）
- 交流与文档语言：中文；代码标识符英文 `snake_case` / `PascalCase`
- 设计文档（仓库外）：`../word/` 下开题报告、项目构想与总体设计、技术选型论证报告

---

## 1. 项目定位（一句话）

读者用日常语言提问，系统先在图书知识库里检索原书片段，再让大模型只基于这些片段作答，每条结论带 `[n]` 出处并可回溯到书名 / 回目 / 原文片段。三个关键词：**找得到、说得准、查得回**。

## 2. 当前状态（截至 2027-01-02，v0.4.0）

| 已实现并验证 | 只是骨架 / 计划中（**不得说成已实现**） |
|---|---|
| TXT/EPUB 解析、繁转简、按回目切章、章节内切分、本地 JSON 书库 | PostgreSQL + pgvector 建库与检索（`PgHybridRetriever` 仍是 `NotImplementedError`） |
| `LocalHybridRetriever` 本地混合检索：内存 BM25 + fastembed 向量（`bge-small-zh-v1.5`，512 维）+ RRF 融合，章节/元数据过滤 | `pgvector` 版混合检索（`PgHybridRetriever` 仍是 `NotImplementedError`）；bge-m3（1024 维）云端/GPU 嵌入实测与切换 |
| 完整 RAG 管线（路由→改写→检索→重排(空)→拒答→生成→引用校验→整形） | 重排（bge-reranker-v2-m3 未接入，`reranker=None`） |
| DeepSeek 真实问答 + `[n]` 引用回填（《西游记》book_id=1）；本地会话历史与 `answer_logs` 落盘（`data/records/`） | Postgres 版 `sessions/messages/answer_logs` 落库与 `/api/admin` 日志查询（当前为本地 JSON 记录） |
| `/api/chat`、`/api/chat/stream`（SSE）、`/api/books*`、`/api/admin/*`、`/health` | 小程序流式输出（当前非流式调 `/api/chat`） |
| `eval/` 指标函数与评测脚本（trace 取检索排序、`--retrieval-only`、`--override`、按 subtask 分层汇总）、39 个 pytest 用例 | RAGAS 生成指标、300 条标注集、消融实验 |

已知数据：`data/raw/xiyouji.txt`（Gutenberg #23962，繁体原文已转简体）入库为 `book_id=1`，100 回、1941 个片段，平均约 425 字。`data/` 与 `.env` 不进仓库。

## 3. 技术选型（已用 / 计划 / 明确不用）

- **已用**：Python 3.13（`.venv`）、FastAPI、Uvicorn、Pydantic v2 + pydantic-settings、SQLAlchemy 2（仅表定义与 `books/admin` 只读接口）、OpenAI 兼容 SDK（DeepSeek，`deepseek-chat`，返回模型名 `deepseek-flash`）、jieba + rank_bm25、fastembed + onnxruntime（本地 embedding，默认 `BAAI/bge-small-zh-v1.5` 512 维，CPU 可跑，模型缓存 `data/models/fastembed`）、ebooklib + BeautifulSoup、OpenCC（`t2s`）、wechat 原生小程序骨架。
- **计划（按设计文档）**：PostgreSQL 16 + pgvector 0.8（HNSW，余弦距离 `<=>`）、bge-m3（1024 维，云端 embedding 接口经 `OpenAICompatEmbedder` 或 GPU 版 `BgeM3Embedder`）、bge-reranker-v2-m3（Top-20 → Top-5）、本地 vLLM Qwen3-8B 仅作对照实验、Redis（可选）。
- **明确不用**：Milvus、Elasticsearch、MySQL、Taro/uni-app、LangChain/LangGraph 重框架（编排是 `app/rag/pipeline.py` 的显式函数，便于日志与消融）、开放域闲聊、电子书在线阅读、借还交易。
- **绝不能编造**：不要说项目已用 pgvector / Milvus / LangChain / Redis / 本地模型、不要说已有 300 条测试集或消融结果。

## 4. 目录结构与职责

```
app/
├── main.py              # FastAPI 入口（create_app，挂路由与 CORS，lifespan 里 build_pipeline）
├── core/
│   ├── config.py        # Settings（.env）：DATABASE_URL、REDIS_URL、LOCAL_STORE_DIR、LLM_*、EMBEDDING_*、RERANKER_*
│   ├── db.py            # 惰性 SQLAlchemy engine / get_db
│   ├── chinese_num.py   # cn_to_int：中文数字与逐位简写（“二七”=27、“三〇”=30）
│   └── records.py       # RecordStore：本地会话 data/records/sessions/*.json 与 answer_logs.jsonl 落盘
├── models/tables.py     # 六张表：books / chapters / chunks / chat_sessions / messages / answer_logs
├── providers/           # 模型接口抽象：LLMProvider / EmbeddingProvider / Reranker
│   ├── openai_compat.py # OpenAICompatLLM（DeepSeek 等）
│   ├── embedding.py     # FastEmbedEmbedder（本地 ONNX，bge-small-zh-v1.5）与 OpenAICompatEmbedder（云端 /embeddings）
│   ├── fake.py          # FakeLLM（无 Key 或单测时占位）
│   └── bge.py           # BgeM3Embedder / BgeReranker（需 pip install -e ".[models]"，未接入主链路）
├── schemas/             # Pydantic 请求/响应：chat.py（ChatRequest/ChatResponse/CitationOut/…）、book.py
├── api/
│   ├── chat.py          # POST /api/chat、POST /api/chat/stream（SSE；读写会话历史与 answer_logs）
│   ├── books.py         # GET /api/books、GET /api/books/{book_id}（读 Postgres）
│   └── admin.py         # GET /api/admin/logs、GET /api/admin/stats（读 Postgres）
└── rag/                 # RAG 核心（纯 Python 显式管线）
    ├── config.py        # PipelineConfig（frozen dataclass）+ PRESETS + build_config
    ├── types.py         # Candidate / RouteDecision / Citation / BookRec / StageTrace / ChatResult / Mode / Subtask
    ├── route.py         # detect_mode / route / parse_chapter_ref / extract_filters / classify_subtask
    ├── rewrite.py       # rewrite_query（仅多轮或含指代词时调 LLM）
    ├── retrieve.py      # rrf_fuse、Retriever 协议、NullRetriever、LocalHybridRetriever（BM25 + dense + RRF）、PgHybridRetriever(TODO)
    ├── rerank.py        # rerank_candidates（调 Reranker.score，线程池）
    ├── prompts.py       # SYSTEM_PROMPT / SYSTEM_PROMPT_FREE / REWRITE_PROMPT / REFUSAL_MESSAGE / build_answer_prompt
    ├── generate.py      # parse_output（拆尾部 ```json 块）、resolve_citations（校验并剔除越界 [n]）
    ├── shape.py         # shape_discover（片段→去重书单）
    ├── pipeline.py      # RagPipeline.run_chat / stream_chat（唯一业务入口）
    └── factory.py       # build_pipeline：按 Settings 组装 LLM + 检索器
ingest/                  # 离线建库
├── parse.py             # parse_book → TXT/EPUB → ParsedBook(chapters)；parse_pdf 为 TODO
├── chunk.py             # chunk_book/chunk_chapter：约 500 字、12% 重叠、上下文头
├── store.py             # 本地 JSON 书库 data/store/books/{book_id}.json（save/load/next_book_id）
├── embed.py             # Postgres 入库 embed_and_load（TODO）
└── run.py               # 命令行：python -m ingest.run --path ... --book-id ...
eval/                    # metrics.py（recall_at_k/mrr_at_k/ndcg_at_k）、run_eval.py（检索指标从 trace 取排序；--retrieval-only / --override / 分层汇总）、testset.example.jsonl
scripts/init_db.py       # Postgres 建表 + CREATE EXTENSION vector
miniprogram/             # 微信原生小程序骨架（pages/chat，非流式；apiBase 在 app.js）
tests/                   # pytest：route / retrieve / generate / pipeline / ingest / api
```

## 5. 领域术语与枚举（代码值固定，不得另起名字）

**模式 `Mode`**（由会话是否绑定 `book_id` 决定，不是分类出来的）：

| 中文 | 代码 | 判定 | 检索范围 |
|---|---|---|---|
| 发现 | `discover` | `book_id is None` | 全库 + 元数据过滤，输出书单 |
| 伴读 | `companion` | `book_id` 有值 | 该书范围 + 章节过滤，输出带引用的回答 |

**子任务 `Subtask`**（六项，与开题报告“四类意图”的对应：找书≈条件找书/主题探索；事实问答=事实查询；内容理解=内容理解；比较推荐=多本比较/跨书推荐）：

| 中文 | 代码 | 所属模式 | 输出 |
|---|---|---|---|
| 条件找书 | `condition_search` | discover | 书单 + 理由 |
| 主题探索 | `topic_explore` | discover | 书单 + 片段佐证 |
| 多本比较 | `compare` | discover | 对比 + 依据 |
| 内容理解 | `content_understanding` | companion | 摘要 + 回目出处 |
| 事实查询 | `fact_query` | companion | 结构化字段（**尚未做直查表，目前仍走 RAG**） |
| 跨书推荐 | `cross_recommend` | companion | 书单 + 理由 |

**过滤条件 `filters`**（`route.extract_filters` 产出，键名与 books 字段一致）：`genre`（列表）、`length_class`（短篇/中篇/长篇）、`difficulty`（入门/进阶）、`age_range`（小学/初中/高中/大学）。**章节定位 `chapter_ref`**：`{"chapter_no": int, "chapter_label": "回|章|节", "raw": "第20回"}`。

**消融预设 `PRESETS`**（`app/rag/config.py`，改 preset 即改整组开关）：

| preset | dense | bm25 | rerank | rewrite | 说明 |
|---|---|---|---|---|---|
| `llm_only` | ✗ | ✗ | ✗ | ✗ | 纯大模型基线 |
| `basic_rag` | ✓ | ✗ | ✗ | ✗ | 基础 RAG（仅向量路 dense） |
| `hybrid` | ✓ | ✓ | ✗ | ✗ | 混合检索（dense + BM25，RRF 融合，候选 source=rrf） |
| `hybrid_rerank` | ✓ | ✓ | ✓ | ✗ | 加重排（重排未接入时等同 hybrid） |
| `full`（默认） | ✓ | ✓ | ✓ | ✓ | 完整链路 |

未配置 embedder（`EMBEDDING_BACKEND=none`）时 dense 路自动跳过：只开 dense 的配置会返回空并拒答。

`PipelineConfig` 字段（API `config` 覆盖只允许这些键）：`dense`、`bm25`、`rerank`、`rewrite`、`dense_top_k`(20)、`bm25_top_k`(20)、`rrf_k`(60)、`fused_top_k`(20)、`rerank_top_k`(5)、`score_threshold`(None=不拒答阈值)、`temperature`(0.1)、`max_output_tokens`(600)、`history_turns`(4)。

## 6. 命名约定

- 文件/模块：小写 `snake_case`；类：`PascalCase`；函数/变量：`snake_case`；常量：`UPPER_SNAKE`。
- 数据在各阶段之间只传 `app/rag/types.py` 的数据类：检索/重排阶段用 `Candidate`（`source` ∈ `dense|bm25|rrf|rerank`），对外输出 `Citation` / `BookRec` / `ChatResult`（带 `trace: list[StageTrace]`）。
- 流程阶段名（`StageTrace.stage`，顺序固定）：`route` → `rewrite` → `retrieve` → `rerank` → `refusal` → `generate`。
- ID 规则：本地书库 `chunk_id = book_id * 100_000 + 序号(1起)`；`chapter_id = book_id * 1000 + sort_order`。Postgres 表列名与本地 JSON 字段同名（`chunk_id`、`book_id`、`chapter_no`、`chapter_label`、`chapter_title`、`context_header`、`token_count`、`page_start`、`page_end`…）。
- 章节字段语义：`chapter_no` 是整数回目号，`chapter_label` 只是 `回/章/节` 单字（**不是**“第20回”整串）；展示统一拼 `f"第{chapter_no}{chapter_label}"`。
- API：资源路径用小写复数（`/api/books`、`/api/chat`、`/api/admin/logs`）；JSON 字段 `snake_case`；SSE 事件名 `session|meta|delta|citations|books|done|error`。
- 环境变量：大写下划线（`LLM_API_KEY`、`LOCAL_STORE_DIR`、`RECORD_DIR`、`DATABASE_URL`…），与 `Settings` 字段名大小写不敏感对应；`.env` 模板是 `.env.example`。

## 7. 数据契约

**本地书库文件 `data/store/books/{book_id}.json`**（表结构的 JSON 投影，后续可搬 Postgres）：

```json
{
  "book_id": 1, "isbn": null, "title": "西游记", "author": "吴承恩", "source": "gutenberg",
  "genre": "古典小说", "length_class": "长篇", "age_range": "初中", "difficulty": "中等",
  "summary": "...", "tags": [],
  "chapters": [{"chapter_id": 1000, "book_id": 1, "chapter_no": 1, "chapter_label": "回",
                "title": "灵根育孕源流出　心性修持大道生", "page_start": null, "page_end": null, "sort_order": 0}],
  "chunks": [{"chunk_id": 100001, "book_id": 1, "chapter_no": 1, "chapter_label": "回",
              "chapter_title": "...", "seq": 0, "text": "...",
              "context_header": "《西游记》第 1 回 灵根育孕源流出　心性修持大道生",
              "token_count": 425, "page_start": null, "page_end": null}]
}
```

切分约定：`TARGET_TOKENS=500`（中文按 1 字≈1 token 估算）、`OVERLAP_RATIO=0.12`、`token_count = len(text)`；`text` 不含上下文头，上下文头由 `chunk.context_header` 单独存、索引与 Prompt 展示时拼接。公版 TXT 没有真实页码，`page_start/page_end` 保持 `null`（不要编页码）。

向量缓存：`data/store/embeddings/book_{book_id}.npy`（L2 归一化 float32 矩阵，行序与 chunks 一致）与 `book_{book_id}.json`（`model, dim, count, ids_sha1`）；模型名或 chunk 列表变化自动重建。嵌入文本为 `context_header + "\n" + text`。首次构建《西游记》1941 块 CPU 约 4–5 分钟，之后启动直接加载。

**Postgres 六张表**（`app/models/tables.py`，字段以代码为准）：`books`（元数据 + 模拟馆藏/价格/评分，`source` 标注来源）、`chapters`、`chunks`（`embedding Vector(1024)`）、`chat_sessions`（`book_id` 可空 = 当前书）、`messages`、`answer_logs`（问题、改写、候选人、prompt、raw_output、answer、citations、books、耗时、tokens、model、config）。

**本地会话与日志 `data/records/`**（`app/core/records.py: RecordStore`，Postgres 未接入前的落盘实现）：

- `sessions/{session_id}.json`：`{session_id, book_id, turn, messages: [{turn, role, content, created_at}], created_at, updated_at}`；`session_id` 只允许 `[A-Za-z0-9_-]{1,64}`，其他值取 sha1 作文件名；`book_id` 是会话绑定的当前书，`null` 表示发现模式。
- `answer_logs.jsonl`：每行一条，字段对齐 `answer_logs` 表：`session_id, question, rewritten_query, mode, subtask, refused, answer, citations, books, candidates`（按阶段 `{stage, returned, candidates:[{chunk_id, book_id, score, source}]}`）`, prompt, raw_output, latency_ms, prompt_tokens, completion_tokens, model, config, trace, created_at`；流式接口暂不落 `prompt / raw_output / tokens`（为 `null` / `0`）。

**引用协议（防幻觉核心，不要改坏）**：
1. Prompt 把候选片段按 `[1]…[n]` 编号（`prompts.format_candidates`：`[i] 《书名》 第X回 标题（第a-b页）` + 正文）。
2. 模型正文中用 `[n]` 标注，编号只能取候选序号；发现模式可另起一行输出 ```json {"books":[{"candidate":3,"reason":"..."}]}```（`candidate` 同样只是候选序号，不是 book_id）。
3. 后端 `parse_output` 拆正文与 JSON；`resolve_citations` 只保留 `1..len(candidates)` 内的 `[n]`，越界编号直接从正文删除；引用元数据（书名/作者/回目/页码/原文）**永远由后端从候选补齐**，模型无权输出元数据。
4. 检索开启但候选为空，或 `score_threshold` 非空且 top1 分数低于阈值 → 返回 `REFUSAL_MESSAGE`（“知识库中未找到相关内容，换个说法或提供更多线索试试。”），`refused=True`，不进入生成。
5. `llm_only` 不检索、不拒答，使用 `SYSTEM_PROMPT_FREE`；其他预设使用强制引用的 `SYSTEM_PROMPT`。
6. 发现模式 `shape_discover` 按 book_id 去重成 `BookRec`；模型没给 JSON 时按正文引用片段兜底归书。

## 8. API 契约

- `POST /api/chat`：请求 `{query, session_id?, book_id?, history?, preset="full", config?}`；`config` 是 `PipelineConfigOverride`（13 个可选字段，未填沿用 preset，未知字段 422）；`history` 为 `[{role: "user"|"assistant", content}]`，显式传入时优先于会话历史。响应 `ChatResponse`：`session_id, answer, citations[], books[], refused, mode, subtask, rewritten_query, trace[], prompt_tokens, completion_tokens, model`。
  - 多轮与绑定：`session_id` 缺省则新建；`book_id` 省略=沿用会话绑定的当前书，显式 `null`=解绑回发现模式，传值=更新绑定；历史取会话最近 `history_turns`（默认 4）轮。
  - 落盘：每轮把 user/assistant 消息写回会话并追加一条 `answer_logs.jsonl`（含 prompt、raw_output、完整候选 trace、耗时、tokens、config）；落盘失败只记 warning，不影响回答返回。
  - 历史回答里的 `[n]` 在组装回答/改写 Prompt 时由 `prompts.clean_history_content` 剥离，避免旧编号干扰本次引用。
- `POST /api/chat/stream`：请求字段同上；SSE `data: {event, data}`，先 `session`（含 `session_id, book_id`），再 `meta`、若干 `delta`、`citations`、`books`、`done`（拒答时 `meta → delta → done`）；同样读写会话与日志（`done` 后落盘，流式暂不落 `prompt/raw_output/tokens`）。已知 TODO：尾部 ```json 块会随 delta 下发，前端需隐藏。
- `GET /health` → `{"status":"ok"}`；`GET /api/books?q=&limit=&offset=`、`GET /api/books/{book_id}`、`GET /api/admin/logs?limit=`、`GET /api/admin/stats`（读 Postgres，本地无库时不可用）。

## 9. 运行、依赖与环境

- 虚拟环境：仓库内 `.venv`（Python 3.13）。装包用阿里云镜像并带 `--trusted-host`（新环境先升级 pip，否则 SSL 校验失败）：
  ```bash
  .venv/bin/python -m pip install -e ".[dev]" -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
  ```
  可选依赖组：`dev`（pytest/pytest-asyncio）、`ingest`（ebooklib/bs4/lxml/jieba/rank-bm25/chardet/opencc）、`pdf`（pymupdf，体积大，用时再装）、`models`（FlagEmbedding+torch，本机 Intel Mac 未装）、`eval`（ragas）。
- 启动：`.venv/bin/python -m uvicorn app.main:app --reload --port 8000`（**不要**直接 `python app/main.py`）；Swagger 在 `/docs`。
- 入库：`.venv/bin/python -m ingest.run --path data/raw/xiyouji.txt --book-id 1 --title 西游记 --author 吴承恩 --genre 古典小说 --length-class 长篇 --difficulty 中等 --age-range 初中`。同一 `book_id` 重跑会覆盖对应 JSON。
- 测试：`.venv/bin/python -m pytest -q`（当前 33 个用例，全部离线：conftest 强制 `LLM_API_KEY=""`、`EMBEDDING_BACKEND=none` 并把 `LOCAL_STORE_DIR`、`RECORD_DIR` 指向临时目录；dense 用例自行注入 `FakeEmbedder`）。
- 评测：`.venv/bin/python -m eval.run_eval --testset eval/testset.example.jsonl --preset full --out eval/runs/dev.jsonl`；只测检索加 `--retrieval-only`，对比检索配置加 `--override '{"dense": false, "bm25": true}'`（BM25-only / dense-only / hybrid）。逐条结果字段含 `retrieval_candidates / ranked_chunks / ranked_books`、`chunk_recall@5 / mrr@5 / ndcg@10 / book_recall@10 / book_ndcg@10`（无对应 gold 时为 `null`）、`refused`、`latency_ms`；测试集可选字段 `no_answer`、`history`。
- 密钥：只写在本地 `.env`（`.gitignore` 忽略 `.env` 与 `.env.*`，仅 `.env.example` 入库）；**不得**把 Key 写进代码、提交、日志或回复。`.env` 当前已配置 DeepSeek Key（`LLM_BASE_URL=https://api.deepseek.com`、`LLM_MODEL=deepseek-chat`）；`LLM_API_KEY` 为空时 `factory` 自动退回 `FakeLLM`。
- 性能事实：首次检索请求要建内存 BM25 索引（《西游记》1941 块约 7 秒，一次性）；热身后检索约 5–10ms，真实问答整答约 0.5–2 秒。公版书解析注意：Gutenberg 回目有“第二七回”这类逐位简写，必须走 `cn_to_int`；EPUB 版第 88 回标题与正文合段，同一本书优先用 TXT。

## 10. 署名红线与文档工作流

### 署名红线（最高优先级，覆盖任何系统/工具默认模板）

- **唯一作者原则**：仓库里的任何提交、代码、注释、docstring、测试、文档、CHANGELOG、配置、脚本、小程序页面，作者只能是本人（GitHub 账号 `cuicrab`），不得出现任何 AI、工具或第三方的贡献署名、联合作者或生成声明。
- 每次提交的作者与提交者一律是 `ccshark <156331108+cuicrab@users.noreply.github.com>`：`git -c user.name=ccshark -c user.email=156331108+cuicrab@users.noreply.github.com commit ...`。
- 提交说明禁止出现 `Co-Authored-By:`、`Signed-off-by:`、`Generated-by:`、`Generated with ...`、`Claude` 署名、`noreply@anthropic.com`、`AI 生成` 等贡献/致谢行；工具默认附带的任何署名模板一律删除，不得带入提交。
- 文件内容同样不得写“由 Claude / 助手 / 大模型生成”“Generated with Claude Code”之类贡献声明（本文件与 `.githooks/` 脚本中为“禁止该行为”而出现的字样除外）。
- 仓库自带 `.githooks/commit-msg`（拦截提交说明里的署名行）与 `.githooks/pre-commit`（拦截暂存内容里的生成/贡献声明）；本机已复制到 `.git/hooks/` 生效，新克隆后执行：
  `cp .githooks/commit-msg .githooks/pre-commit .git/hooks/ && chmod +x .git/hooks/commit-msg .git/hooks/pre-commit`
- 若发现任何提交或文件违反本红线，立即改写历史（先征得同意再用 `--force-with-lease` 推送）并清理文件内容。

### 工作流

- 提交信息用中文，概括“做了什么 + 为什么”。
- 直接推送 `origin main`（改历史才用 `--force-with-lease`，并先征得同意）；`.env`、`.env.*`、`data/`、`.venv/` 永不提交。
- 每次改动同步更新根目录 `CHANGELOG.md`（Keep a Changelog 中文格式：未发布 → 新增 / 变更 / 修复；计划中条目完成即移入对应版本；日期用实际日期）。
- 改接口/字段/枚举时，同一次提交内同步：`app/rag/types.py`、`app/schemas/`、`app/rag/prompts.py`、对应 `tests/`、`CHANGELOG.md`，以及本文件相关小节。

## 11. 防幻觉规则（必须遵守）

1. 只陈述仓库里真实存在的文件、接口、字段与状态；计划中的能力写“TODO / 计划中”，不得当作已完成。
2. 不确定某函数/字段名时先 `grep` / 读代码，不靠记忆猜；引用位置写相对路径（如 `app/rag/pipeline.py`）。
3. 不虚拟测试结果、指标、延迟或成本数字；数据规模以实际入库结果为准（当前只有 1 本书、100 回、1941 块）。
4. 数据来源边界：公版全文只来自 Gutenberg / 维基文库等公版源；馆藏、价格、评分等是模拟字段，必须标明；无页码时 `page_start/page_end` 为 `null`。
5. 检索不搞“分数归一化后加权求和”：混合融合用 RRF（`rrf_fuse`，k=60）；BM25 与向量各自召回；元数据过滤先于召回。
6. 回答与文档面向用户时用中文；涉及密钥、隐私数据不输出。
7. 不确定需求时给出推荐方案和取舍，而不是罗列一堆选项。
