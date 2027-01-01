# 更新日志

本项目的主要更新记录在此。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

### 新增

- `CLAUDE.md` 项目底层约定：定位、当前状态、技术选型（已用/计划/不用）、目录职责、术语与枚举、命名约定、数据契约与引用协议、API 契约、运行环境、Git 工作流与防幻觉规则
- 署名红线：仓库内所有提交与文件作者只留本人 `cuicrab`，禁止任何 AI/工具/第三方贡献署名或生成声明；新增 `.githooks/commit-msg` 与 `.githooks/pre-commit` 本地钩子拦截违规提交说明与暂存内容
- `app/core/records.py` `RecordStore`：本地会话（`data/records/sessions/*.json`）与问答日志（`answer_logs.jsonl`）落盘，字段与 `answer_logs` 表对齐；非法 `session_id` 哈希成文件名防目录穿越
- `/api/chat` 与 `/api/chat/stream` 多轮会话：自动读写历史与当前书绑定（`book_id` 省略继承、显式 `null` 解绑、传值更新），请求可用 `history` 显式覆盖；历史回答的 `[n]` 在 Prompt 组装时剥离
- retrieve / rerank 阶段的 trace 记录完整候选列表（`chunk_id, book_id, score, source`），并随 `answer_logs` 落盘供复现与消融
- 新增会话记录、本地日志、多轮绑定与历史清理相关单测（共 29 个）

### 变更

- `.gitignore` 补充忽略 `.env.*`（保留 `.env.example` 模板），避免本地密钥文件被误提交
- `/api/chat` 的 `config` 覆盖字段改为类型化模型 `PipelineConfigOverride`（未知字段直接 422），Swagger `/docs` 不再生成 `additionalProp1` 占位示例
- `Settings` 新增 `RECORD_DIR`（默认 `data/records`），`.env.example` 同步；`ChatRequest` 新增可选 `history` 字段

### 修复

- 中文数字解析支持逐位简写（“第二七回”→ 27、“第三〇回”→ 30、“第一一回”→ 11），修复 Gutenberg 版《西游记》第 11–13、21–29、31–39 等回章节号错位、引用显示错误回目的问题

### 计划中

- `PgHybridRetriever`：pgvector 稠密检索 + BM25 稀疏检索 + 元数据前置过滤 + RRF 融合
- bge-m3 嵌入（本地 FlagEmbedding 或云端 embedding API）与增量建库
- 接入 bge-reranker-v2-m3 重排
- PostgreSQL 版 `sessions / messages / answer_logs` 落库与 `/api/admin` 日志查询（当前为本地 JSON 记录）
- 小程序流式输出（`enableChunked`）与可点击引用卡片

## [0.2.0] - 2026-12-30

### 新增

- `ingest/` 单本书离线建库链路：TXT / EPUB 解析（剥离 Gutenberg 声明、繁体转简体、按回目重建章节树）、章节内切分（默认约 500 字、12% 重叠、拼接上下文头）、本地 JSON 书库 `ingest/store.py`
- 命令行入库 `python -m ingest.run --path <txt|epub>`，支持 `--book-id`、元数据覆盖与自动编号
- `LocalBM25Retriever`：本地书库 + jieba 分词 + rank_bm25 内存检索；伴读按 `book_id` / 章节号过滤，发现按题材 / 篇幅 / 难度 / 适读年龄过滤
- 中文数字工具 `app/core/chinese_num.py`（路由与文档解析共用）
- Candidate / Citation 补齐 `chapter_no`，Prompt 与引用显示“第20回 黄风岭唐僧有难”
- 解析、切分、本地检索的单元测试

### 变更

- `build_pipeline` 默认检索器由 `NullRetriever` 切换为 `LocalBM25Retriever`
- `Settings` 新增 `LOCAL_STORE_DIR`（默认 `data/store`）
- `pyproject.toml`：`ingest` 依赖组新增 `opencc-python-reimplemented`，`pymupdf` 拆到独立 `pdf` 可选组

## [0.1.0] - 2026-12-30

### 新增

- 项目骨架：FastAPI 服务入口，以及 `/health`、`/api/chat`、`/api/chat/stream`（SSE）、`/api/books`、`/api/admin` 接口
- RAG 管线 `RagPipeline`：路由 → 查询改写 → 检索 → 重排 → 低分拒答 → 生成 → 引用校验 → 结果整形，全链路带阶段耗时 trace
- 消融预设 `PRESETS`：`llm_only` / `basic_rag` / `hybrid` / `hybrid_rerank` / `full`
- 引用机制：模型只输出参考资料序号 `[n]`，越界编号自动剔除，出处元数据由后端从候选片段补齐
- 数据模型：`books` / `chapters` / `chunks`（pgvector 向量列）/ `chat_sessions` / `messages` / `answer_logs` 六张表
- 模型接口：OpenAI 兼容 LLM、bge-m3 嵌入、bge-reranker-v2-m3 重排、离线占位 `FakeLLM`
- 离线建库模块 `ingest/`、评测脚本 `eval/`（Recall/MRR/nDCG 指标与示例测试集）、微信小程序基础页面、建表脚本 `scripts/init_db.py`
- 16 个单元测试

### 变更

- 本地目录改为纯 ASCII 路径：`毕设/code` → `bishe/book-rag-miniprogram`，避免中文路径引发工具链问题
- 重建虚拟环境并整理开发依赖（`pyproject.toml` 含 `ingest` / `models` / `eval` / `dev` 可选依赖组）
