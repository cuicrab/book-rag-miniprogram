# 更新日志

本项目的主要更新记录在此。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

### 计划中

- `ingest/` 离线建库流水线：EPUB 解析、章节切分、bge-m3 嵌入入库
- `PgHybridRetriever`：pgvector 稠密检索 + BM25 稀疏检索 + 元数据前置过滤 + RRF 融合
- 接入 bge-reranker-v2-m3 重排
- `/api/chat` 会话历史与 `answer_logs` 落库
- 小程序流式输出（`enableChunked`）与可点击引用卡片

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
