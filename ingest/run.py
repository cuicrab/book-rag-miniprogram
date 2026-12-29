import argparse
import json
from pathlib import Path

from ingest.chunk import chunk_book
from ingest.parse import parse_book
from ingest.store import next_book_id, save_book


def main() -> None:
    parser = argparse.ArgumentParser(description="离线建库：解析 → 章节切分 → 写入本地书库（第 1 周单本书链路）")
    parser.add_argument("--path", type=Path, required=True, help="TXT / EPUB 文件路径")
    parser.add_argument("--book-id", type=int, default=None, help="书的编号，缺省自动顺延")
    parser.add_argument("--store", default="data/store", help="本地书库目录")
    parser.add_argument("--title", default=None)
    parser.add_argument("--author", default=None)
    parser.add_argument("--genre", default=None)
    parser.add_argument("--length-class", dest="length_class", default=None)
    parser.add_argument("--difficulty", default=None)
    parser.add_argument("--age-range", dest="age_range", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--no-simplify", action="store_true", help="不做繁→简转换")
    args = parser.parse_args()

    book = parse_book(args.path, simplify=not args.no_simplify)
    if args.title:
        book.title = args.title
    if args.author:
        book.author = args.author

    book_id = args.book_id if args.book_id is not None else next_book_id(args.store)
    drafts = chunk_book(book)
    meta = {
        k: v
        for k, v in {
            "genre": args.genre,
            "length_class": args.length_class,
            "difficulty": args.difficulty,
            "age_range": args.age_range,
            "summary": args.summary,
        }.items()
        if v is not None
    }
    record = save_book(args.store, book_id=book_id, book=book, drafts_by_chapter=drafts, meta=meta)

    chunks = record["chunks"]
    avg = sum(c["token_count"] for c in chunks) / len(chunks) if chunks else 0
    print(
        json.dumps(
            {
                "book_id": book_id,
                "title": book.title,
                "author": book.author,
                "chapters": len(record["chapters"]),
                "chunks": len(chunks),
                "avg_chunk_chars": round(avg, 1),
                "store": str(Path(args.store) / "books" / f"{book_id}.json"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
