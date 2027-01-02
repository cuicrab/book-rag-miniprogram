# 更新日志

本项目的主要更新记录在此。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

### 计划中

- 扩量公版书（书目清单 `data/catalog.jsonl`、`ingest/run.py --catalog` 批量入库、`scripts/check_ingest.py` 入库质检）
- 开发集标注（`eval/dev.jsonl` 约 40 条，六类子任务 + `no_answer`）与标注辅助脚本 `eval/label_helper.py`
- 第一版 baseline 对比表（BM25-only / dense-only / hybrid + 完整链路的拒答率、延迟、tokens）
- PostgreSQL + pgvector 版混合检索（本地内存版 dense + BM25 + RRF 已实现，见 `LocalHybridRetriever`）
- bge-m3（1024 维）云端/GPU 嵌入实测与切换、增量建库（当前本地用 `bge-small-zh-v1.5`）
- 接入 bge-reranker-v2-m3 重排
- PostgreSQL 版 `sessions / messages / answer_logs` 落库与 `/api/admin` 日志查询（当前为本地 JSON 记录）
- 小程序流式输出（`enableChunked`）与可点击引用卡片

## [0.4.0] - 2027-01-02

### 新增

- `eval/run_eval.py` 新增 `--retrieval-only`（别名 `--skip-llm`）：只跑路由 → 改写 → 检索 → 重排，不调生成模型，用于零成本的纯检索评测；该模式下默认关闭 `rewrite` 以免触发 LLM 改写（`--override` 显式指定 `rewrite` 时以覆盖为准）
- `eval/run_eval.py` 新增 `--override '<JSON>'`：经 `build_config` 校验后覆盖 `PipelineConfig` 任意字段（非法 JSON、非对象、未知字段直接报错退出），不改预设即可对比 BM25-only、dense-only、hybrid 三组检索配置
- 评测汇总按 `subtask` 分层：控制台表格输出 overall 行 + 各子任务行（`n`、`chunk_R@5`、`MRR@5`、`nDCG@10`、`book_R@10`、`book_nDCG@10`、`refusal`、`avg_ms`），单列 `no_answer` 子集拒答率与平均延迟，并附同内容的 JSON 汇总行
- 逐条结果补充 `retrieval_only`、`no_answer`、`predicted_subtask`、`rewritten_query`、`retrieval_candidates`（trace 中的完整候选 `chunk_id / book_id / score / source`）、`ranked_chunks`、`ranked_books`、`book_ndcg@10`；测试集支持可选字段 `no_answer`（知识库无答案题，用于测拒答）、`history`（多轮历史）
- 评测开始前预热书库、BM25 索引与向量缓存，避免首题冷启动（BM25 建索引约 7 秒）混入平均延迟；预热后示例集三组配置平均延迟约 8–18ms
- `tests/test_eval.py` 新增 6 个用例：`rerank` 阶段优先取排序、`book_id` 去重保序、`--override` 解析与非法输入、trace 排序与 `citations` 对照（含 MRR / nDCG 校验）、`--retrieval-only` 不调 LLM 且应用覆盖、分层汇总与 `no_answer` 拒答率（测试总数 39）

### 修复

- 检索指标取数错误：原实现用模型正文引用的 `citations` / `books` 当检索排序（通常只有 1–3 条，且受生成结果影响），现改为从 `trace` 的 `retrieve` / `rerank` 阶段读取完整候选顺序（有 `rerank` 阶段取重排后的顺序）：带 `gold_chunks` 的题算 chunk Recall@5、MRR@5、nDCG@10；带 `gold_books` 的题按候选顺序对 `book_id` 去重取首次出现，算书级 Recall@10、nDCG@10；无对应 gold 的指标记为 `null` 并在汇总中跳过，不再按 0 计入均值
- `eval/testset.example.jsonl` 的占位 gold ID（`chunk_id` 101/102、`book_id` 12/15/27 在书库中都不存在）换成《西游记》真实 `chunk_id` / `book_id`；发现题查询改为现有书库可命中的“想找本长篇古典小说”，发现类只标书级 gold；示例集跑通 BM25-only / dense-only / hybrid 三组检索-only 评测（输出 `eval/runs/dev.jsonl` 等，该目录不入库）

### 变更

- `eval/run_eval.py` 的 `evaluate()` 参数扩展：`preset` 默认值改为 `"full"`，新增关键字参数 `overrides`、`retrieval_only`；`--out` 默认仍为 `eval/runs/dev.jsonl`

## [0.3.0] - 2027-01-01

### 新增

- `CLAUDE.md` 项目底层约定：定位、当前状态、技术选型（已用/计划/不用）、目录职责、术语与枚举、命名约定、数据契约与引用协议、API 契约、运行环境、Git 工作流与防幻觉规则
- 署名红线：仓库内所有提交与文件作者只留本人 `cuicrab`，禁止任何 AI/工具/第三方贡献署名或生成声明；新增 `.githooks/commit-msg` 与 `.githooks/pre-commit` 本地钩子拦截违规提交说明与暂存内容
- `app/core/records.py` `RecordStore`：本地会话（`data/records/sessions/*.json`）与问答日志（`answer_logs.jsonl`）落盘，字段与 `answer_logs` 表对齐；非法 `session_id` 哈希成文件名防目录穿越
- `/api/chat` 与 `/api/chat/stream` 多轮会话：自动读写历史与当前书绑定（`book_id` 省略继承、显式 `null` 解绑、传值更新），请求可用 `history` 显式覆盖；历史回答的 `[n]` 在 Prompt 组装时剥离
- retrieve / rerank 阶段的 trace 记录完整候选列表（`chunk_id, book_id, score, source`），并随 `answer_logs` 落盘供复现与消融
- 新增会话记录、本地日志、多轮绑定与历史清理相关单测（共 29 个）
- `LocalHybridRetriever`（原 `LocalBM25Retriever` 升级）：内存 BM25 + 稠密向量（余弦相似度）+ RRF 融合，候选 `source` 为 `bm25` / `dense` / `rrf`；向量按书缓存 `data/store/embeddings/book_{id}.npy`，chunk 变化或换模型自动重建
- `FastEmbedEmbedder`（fastembed + onnxruntime，本地 CPU，默认 `BAAI/bge-small-zh-v1.5` 512 维）与 `OpenAICompatEmbedder`（兼容 `/embeddings`，预留给云端 bge-m3）
- 单元测试：dense 路检索、向量路章节/元数据过滤、混合 RRF 融合与去重、无 embedder 时降级（共 33 个）

### 变更

- `.gitignore` 补充忽略 `.env.*`（保留 `.env.example` 模板），避免本地密钥文件被误提交
- `/api/chat` 的 `config` 覆盖字段改为类型化模型 `PipelineConfigOverride`（未知字段直接 422），Swagger `/docs` 不再生成 `additionalProp1` 占位示例
- `Settings` 新增 `RECORD_DIR`（默认 `data/records`），`.env.example` 同步；`ChatRequest` 新增可选 `history` 字段
- `Settings` 新增 `EMBEDDING_BACKEND`（`fastembed` / `openai` / `none`，默认 `fastembed`）、`EMBEDDING_CACHE_DIR`、`EMBEDDING_BASE_URL`、`EMBEDDING_API_KEY`；`EMBEDDING_MODEL` 默认改为 `BAAI/bge-small-zh-v1.5`、`EMBEDDING_DIM=512`；`pyproject.toml` 主依赖新增 `fastembed>=0.4`
- `build_pipeline` 按 `EMBEDDING_BACKEND` 构建 embedder 并注入 `LocalHybridRetriever`；`basic_rag` 预设现在走 dense 路，`hybrid` / `full` 走 RRF（《西游记》实测：dense 检索 10–30ms，首次向量化 1941 块约 4.7 分钟已缓存）

### 修复

- 中文数字解析支持逐位简写（“第二七回”→ 27、“第三〇回”→ 30、“第一一回”→ 11），修复 Gutenberg 版《西游记》第 11–13、21–29、31–39 等回章节号错位、引用显示错误回目的问题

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
