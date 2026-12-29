"""建表脚本：python -m scripts.init_db（需先启动 PostgreSQL 并安装 pgvector 扩展）。"""

from sqlalchemy import text

from app.core.db import get_engine
from app.models.tables import Base


def main() -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    print("tables created:", ", ".join(Base.metadata.tables))


if __name__ == "__main__":
    main()
