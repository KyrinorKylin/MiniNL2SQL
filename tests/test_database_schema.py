"""Schema 获取工具测试（阶段 1）。

覆盖 ``src/database/schema.py`` 的元数据抽取与文本渲染：

- 表发现：排序、排除 ``sqlite_`` 内部表与视图、单表读取、大小写匹配；
- 字段元数据：类型大写化、无类型字段回退 ``UNKNOWN``、主键标记与复合主键；
- 外键元数据：显式/隐式外键、复合外键、自引用、引用缺失表、无声明不推断；
- 文本渲染：表头、字段、主键、外键格式，空库与无主键/无外键场景。

测试库由临时目录自建，通过 monkeypatch 把 ``schema`` 模块的
``database_connection`` 指向临时配置，不依赖 ``data/``。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.database.connection import DatabaseNotFoundError
from src.database.schema import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKeyInfo,
    format_schema,
    get_schema,
    get_schema_text,
)
from src.utils.config import DatabaseConfig

# 覆盖各类元数据边界：复合主键、显式/隐式外键、自引用、缺失被引用表、无类型字段等
EDGE_SCHEMA = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT
);

CREATE TABLE products (
    sku TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    price REAL
);

-- AUTOINCREMENT 会额外生成 sqlite_sequence 内部表，用于验证过滤逻辑
CREATE TABLE orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id INTEGER NOT NULL REFERENCES customers,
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

CREATE TABLE area (
    country TEXT NOT NULL,
    code TEXT NOT NULL,
    name TEXT,
    PRIMARY KEY (country, code)
);

-- 显式复合外键
CREATE TABLE branch (
    id INTEGER PRIMARY KEY,
    area_country TEXT,
    area_code TEXT,
    FOREIGN KEY (area_country, area_code) REFERENCES area(country, code)
);

-- 省略被引用字段的复合外键，应回退到 area 的复合主键
CREATE TABLE office (
    id INTEGER PRIMARY KEY,
    area_country TEXT,
    area_code TEXT,
    FOREIGN KEY (area_country, area_code) REFERENCES area
);

CREATE TABLE employee (
    id INTEGER PRIMARY KEY,
    manager_id INTEGER REFERENCES employee(id),
    name TEXT
);

-- 省略被引用字段的单列外键，应回退到 products 主键
CREATE TABLE shipment (
    id INTEGER PRIMARY KEY,
    product_sku TEXT REFERENCES products
);

-- 与 customers 有同名字段但未声明外键，不应被推断为关联
CREATE TABLE customer_notes (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER
);

-- 引用不存在的表，被引用字段回退时用 "?" 占位
CREATE TABLE orphan (
    id INTEGER PRIMARY KEY,
    parent_id INTEGER REFERENCES missing_parent
);

CREATE TABLE log (
    message TEXT,
    created_at TEXT
);

CREATE TABLE typed (
    a INT,
    b VARCHAR(20),
    c,
    d BLOB,
    e timestamp
);

CREATE VIEW customer_names AS SELECT name FROM customers;
"""

# 含双引号与空格的标识符，单独拼接以避开 Python 三引号冲突
WEIRD_TABLE_SQL = 'CREATE TABLE "weird ""table""" ("odd ""col""" TEXT, normal INTEGER);'

EXPECTED_TABLES = (
    "area",
    "branch",
    "customer_notes",
    "customers",
    "employee",
    "log",
    "office",
    "order_items",
    "orders",
    "orphan",
    "products",
    "shipment",
    "typed",
    'weird "table"',
)


@pytest.fixture
def edge_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """构建元数据边界库，并把 schema 模块的连接入口指向该临时库。"""
    db_dir = tmp_path / "database"
    db_path = db_dir / "edge" / "edge.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)
    try:
        connection.executescript(EDGE_SCHEMA + WEIRD_TABLE_SQL)
        connection.commit()
    finally:
        connection.close()

    config = DatabaseConfig(
        database_dir=db_dir,
        path_template="{dir}/{db_id}/{db_id}.sqlite",
        query_timeout=5.0,
    )

    import src.database.schema as schema_module

    real_database_connection = schema_module.database_connection
    monkeypatch.setattr(
        schema_module,
        "database_connection",
        lambda db_id: real_database_connection(db_id, config=config),
    )
    return db_path


def _table(schema: DatabaseSchema, name: str):
    return next(table for table in schema.tables if table.name == name)


class TestTableDiscovery:
    """表列表的发现、过滤与定位。"""

    def test_lists_user_tables_in_sorted_order(self, edge_db: Path):
        assert tuple(table.name for table in get_schema("edge").tables) == EXPECTED_TABLES

    def test_excludes_sqlite_internal_tables(self, edge_db: Path):
        # orders 使用 AUTOINCREMENT，sqlite_master 中存在 sqlite_sequence
        assert "sqlite_sequence" not in EXPECTED_TABLES
        names = [table.name for table in get_schema("edge").tables]
        assert "sqlite_sequence" not in names

    def test_excludes_views(self, edge_db: Path):
        names = [table.name for table in get_schema("edge").tables]
        assert "customer_names" not in names

    def test_single_table_selection(self, edge_db: Path):
        schema = get_schema("edge", "customers")
        assert schema.db_id == "edge"
        assert tuple(table.name for table in schema.tables) == ("customers",)

    def test_table_name_is_matched_case_insensitively(self, edge_db: Path):
        schema = get_schema("edge", "CUSTOMERS")
        assert tuple(table.name for table in schema.tables) == ("customers",)

    def test_table_name_whitespace_is_stripped(self, edge_db: Path):
        schema = get_schema("edge", "  customers  ")
        assert tuple(table.name for table in schema.tables) == ("customers",)

    def test_special_identifier_is_matched(self, edge_db: Path):
        schema = get_schema("edge", 'WEIRD "TABLE"')
        assert tuple(table.name for table in schema.tables) == ('weird "table"',)

    def test_missing_table_raises_value_error(self, edge_db: Path):
        with pytest.raises(ValueError, match="表不存在"):
            get_schema("edge", "not_exists")

    @pytest.mark.parametrize("table_name", ["", "   ", 123])
    def test_invalid_table_name_raises_value_error(self, edge_db: Path, table_name):
        with pytest.raises(ValueError):
            get_schema("edge", table_name)

    def test_invalid_table_name_is_checked_before_database_access(self, edge_db: Path):
        # 参数校验应先于连接数据库，因此即使 db_id 不存在也抛 ValueError
        with pytest.raises(ValueError):
            get_schema("missing_db", "   ")

    def test_missing_database_raises_not_found(self, edge_db: Path):
        with pytest.raises(DatabaseNotFoundError):
            get_schema("missing_db")


class TestColumnMetadata:
    """字段类型与主键元数据。"""

    def test_reads_column_types_and_primary_key_flag(self, edge_db: Path):
        assert _table(get_schema("edge"), "customers").columns == (
            ColumnInfo("id", "INTEGER", primary_key=True),
            ColumnInfo("name", "TEXT"),
            ColumnInfo("city", "TEXT"),
        )

    def test_types_are_uppercased_and_untyped_column_falls_back(self, edge_db: Path):
        assert _table(get_schema("edge"), "typed").columns == (
            ColumnInfo("a", "INT"),
            ColumnInfo("b", "VARCHAR(20)"),
            ColumnInfo("c", "UNKNOWN"),
            ColumnInfo("d", "BLOB"),
            ColumnInfo("e", "TIMESTAMP"),
        )

    @pytest.mark.parametrize(
        ("table_name", "expected"),
        [
            ("customers", ("id",)),
            ("order_items", ("order_id", "sku")),
            ("area", ("country", "code")),
            ("typed", ()),
            ("log", ()),
        ],
    )
    def test_primary_key_columns(self, edge_db: Path, table_name, expected):
        assert _table(get_schema("edge"), table_name).primary_key_columns == expected

    def test_special_identifier_columns(self, edge_db: Path):
        table = _table(get_schema("edge"), 'weird "table"')
        assert table.columns == (
            ColumnInfo('odd "col"', "TEXT"),
            ColumnInfo("normal", "INTEGER"),
        )


class TestForeignKeyMetadata:
    """外键分组、隐式被引用字段回退与不做推断。"""

    def test_multiple_foreign_keys_are_grouped_per_relation(self, edge_db: Path):
        assert set(_table(get_schema("edge"), "order_items").foreign_keys) == {
            ForeignKeyInfo(("sku",), "products", ("sku",)),
            ForeignKeyInfo(("order_id",), "orders", ("id",)),
        }

    def test_implicit_single_column_reference_falls_back_to_primary_key(
        self, edge_db: Path
    ):
        assert set(_table(get_schema("edge"), "orders").foreign_keys) == {
            ForeignKeyInfo(("customer_id",), "customers", ("id",)),
        }
        assert set(_table(get_schema("edge"), "shipment").foreign_keys) == {
            ForeignKeyInfo(("product_sku",), "products", ("sku",)),
        }

    def test_implicit_composite_reference_falls_back_to_composite_primary_key(
        self, edge_db: Path
    ):
        assert set(_table(get_schema("edge"), "office").foreign_keys) == {
            ForeignKeyInfo(
                ("area_country", "area_code"), "area", ("country", "code")
            ),
        }

    def test_explicit_composite_foreign_key(self, edge_db: Path):
        assert set(_table(get_schema("edge"), "branch").foreign_keys) == {
            ForeignKeyInfo(
                ("area_country", "area_code"), "area", ("country", "code")
            ),
        }

    def test_self_referencing_foreign_key(self, edge_db: Path):
        assert set(_table(get_schema("edge"), "employee").foreign_keys) == {
            ForeignKeyInfo(("manager_id",), "employee", ("id",)),
        }

    def test_undeclared_relationship_is_not_inferred(self, edge_db: Path):
        # customer_notes.customer_id 与 customers.id 同名，但未声明外键
        assert _table(get_schema("edge"), "customer_notes").foreign_keys == ()

    def test_missing_referenced_table_uses_placeholder(self, edge_db: Path):
        assert set(_table(get_schema("edge"), "orphan").foreign_keys) == {
            ForeignKeyInfo(("parent_id",), "missing_parent", ("?",)),
        }

    def test_table_without_foreign_keys_has_empty_tuple(self, edge_db: Path):
        assert _table(get_schema("edge"), "area").foreign_keys == ()


class TestFormatSchema:
    """结构化文本渲染。"""

    def test_single_table_block(self, edge_db: Path):
        expected = (
            "Database: edge (1 tables)\n"
            "\n"
            "Table: customers\n"
            "  Columns:\n"
            "    - id: INTEGER, primary key\n"
            "    - name: TEXT\n"
            "    - city: TEXT\n"
            "  Primary Key: id\n"
        )
        assert get_schema_text("edge", "customers") == expected

    def test_composite_primary_key_and_foreign_keys(self, edge_db: Path):
        text = get_schema_text("edge", "order_items")
        assert "  Primary Key: order_id, sku" in text
        assert "  Foreign Keys:" in text
        assert "    - (sku) -> products(sku)" in text
        assert "    - (order_id) -> orders(id)" in text

    def test_composite_foreign_key_rendering(self, edge_db: Path):
        text = get_schema_text("edge", "office")
        assert "    - (area_country, area_code) -> area(country, code)" in text

    def test_type_rendering(self, edge_db: Path):
        text = get_schema_text("edge", "typed")
        assert "    - a: INT" in text
        assert "    - b: VARCHAR(20)" in text
        assert "    - c: UNKNOWN" in text
        assert "    - e: TIMESTAMP" in text

    def test_table_without_primary_key_or_foreign_key_sections(self, edge_db: Path):
        text = get_schema_text("edge", "log")
        assert "Table: log" in text
        assert "Primary Key:" not in text
        assert "Foreign Keys:" not in text

    def test_special_identifier_rendering(self, edge_db: Path):
        text = get_schema_text("edge", 'weird "table"')
        assert 'Table: weird "table"' in text
        assert '    - odd "col": TEXT' in text

    def test_empty_schema_rendering(self):
        empty = DatabaseSchema(db_id="empty", tables=())
        assert format_schema(empty) == "Database: empty (0 tables)\n\n(no tables)\n"

    def test_header_reports_table_count(self, edge_db: Path):
        assert get_schema_text("edge").startswith(
            f"Database: edge ({len(EXPECTED_TABLES)} tables)\n"
        )

    def test_output_has_no_trailing_whitespace(self, edge_db: Path):
        text = get_schema_text("edge")
        assert text.endswith("\n")
        assert not text.endswith("\n\n")
        assert all(line == line.rstrip() for line in text.splitlines())

    def test_get_schema_text_matches_format_schema(self, edge_db: Path):
        assert get_schema_text("edge") == format_schema(get_schema("edge"))


class TestRealSpiderSchema:
    """默认配置下真实 Spider 数据的冒烟测试（数据缺失时跳过）。"""

    def test_academic_schema(self, academic_db_path: Path):
        schema = get_schema("academic")
        assert schema.db_id == "academic"
        names = [table.name for table in schema.tables]
        assert "author" in names

        author = next(table for table in schema.tables if table.name == "author")
        assert "aid" in author.primary_key_columns

        text = get_schema_text("academic", "author")
        assert text.startswith("Database: academic (1 tables)")
        assert "Table: author" in text
