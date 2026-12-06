"""pytest 公共夹具。

约定：
- 测试自建临时 SQLite 库，不依赖 ``data/`` 目录，保证离线可复现；
- 样例库刻意包含主键、复合主键、外键与普通字段，供后续 Schema / SQL 工具测试复用；
- 真实 Spider 数据只做轻量冒烟测试，数据缺失时自动跳过。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.utils.config import DatabaseConfig, ConfigError, load_database_config

# 样例库目录布局：<tmp>/database/shop/shop.sqlite，与默认 path_template 保持一致
_SAMPLE_DB_ID = "shop"
_PATH_TEMPLATE = "{dir}/{db_id}/{db_id}.sqlite"

_SAMPLE_SCHEMA = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT
);

CREATE TABLE products (
    sku TEXT PRIMARY KEY,
    title TEXT NOT NULL
);

CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    amount REAL
);

CREATE TABLE order_items (
    order_id INTEGER NOT NULL,
    sku TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    PRIMARY KEY (order_id, sku),
    FOREIGN KEY (order_id) REFERENCES orders(id),
    FOREIGN KEY (sku) REFERENCES products(sku)
);

INSERT INTO customers (id, name, city) VALUES
    (1, 'Ann', 'NYC'),
    (2, 'Bob', 'LA'),
    (3, 'Cy', 'NYC');

INSERT INTO products (sku, title) VALUES
    ('A', 'Apple'),
    ('B', 'Banana');

INSERT INTO orders (id, customer_id, amount) VALUES
    (1, 1, 10.0),
    (2, 1, 5.0),
    (3, 2, 20.0);

INSERT INTO order_items (order_id, sku, quantity) VALUES
    (1, 'A', 2),
    (1, 'B', 1),
    (2, 'A', 5);
"""

# 样例库各表行数约定：customers 3、products 2、orders 3、order_items 3


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    """构建只读测试用的样例数据库，返回其 sqlite 文件路径。"""
    db_dir = tmp_path / "database"
    db_path = db_dir / _SAMPLE_DB_ID / f"{_SAMPLE_DB_ID}.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)
    try:
        connection.executescript(_SAMPLE_SCHEMA)
        connection.commit()
    finally:
        connection.close()
    return db_path


@pytest.fixture
def db_config(sample_db: Path) -> DatabaseConfig:
    """指向样例库所在目录的数据库配置。"""
    return DatabaseConfig(
        database_dir=sample_db.parent.parent,  # <tmp>/database
        path_template=_PATH_TEMPLATE,
        query_timeout=5.0,
    )


@pytest.fixture
def corrupt_db(tmp_path: Path) -> Path:
    """内容不是合法 SQLite 格式的损坏库文件。"""
    path = tmp_path / "corrupt.sqlite"
    path.write_bytes(b"this is not a sqlite database\n" * 16)
    return path


@pytest.fixture(scope="module")
def academic_db_path() -> Path:
    """默认配置下真实 Spider ``academic`` 库路径；数据缺失则跳过相关测试。"""
    try:
        config = load_database_config()
    except ConfigError as exc:  # pragma: no cover - 仅在配置缺失时触发
        pytest.skip(f"默认数据库配置不可用: {exc}")

    path = Path(
        config.path_template.format(dir=config.database_dir, db_id="academic")
    )
    if not path.is_file():  # pragma: no cover - 仅在未下载数据集时触发
        pytest.skip("未找到 data/raw/database/academic，跳过真实数据冒烟测试")
    return path
