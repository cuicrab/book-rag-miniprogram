import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="离线建库：EPUB/PDF → 章节树 → chunk → 嵌入 → 入库")
    parser.add_argument("--path", type=Path, required=True, help="待入库的图书文件路径")
    args = parser.parse_args()

    # 目标流程（第 2-3 周串起来）：
    #   parsed = parse_book(args.path)
    #   drafts = chunk_book(parsed)
    #   embedder = BgeM3Embedder(get_settings().embedding_model, get_settings().embedding_dim)
    #   with get_session_factory()() as db:
    #       n = embed_and_load(db, parsed, drafts, embedder)
    raise NotImplementedError(f"TODO(第 2-3 周)：串联 ingest 流水线，当前输入 {args.path}")


if __name__ == "__main__":
    main()
