"""数据库连接层测试（阶段 1 第一部分）。

覆盖 ``src/database/connection.py`` 的三个入口：

- :func:`resolve_database_path`：db_id -> 文件路径的解析与校验；
- :func:`connect_database`：只读连接、损坏检测、锁等待与执行超时；
- :func:`database_connection`：自动关闭的上下文管理器。

测试全部基于 ``tests/conftest.py`` 中的临时样例库，不依赖 ``data/``；
真实 Spider 数据仅做冒烟验证，数据缺失时自动跳过。
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from src.database.connection import (
    DatabaseConnectionError,
    DatabaseNotFoundError,
    QueryTimeoutError,
    SQLiteConnection,
    connect_database,
    database_connection,
    resolve_database_path,
)
from src.utils.config import DatabaseConfig, DatabaseConfigError

# 无限递归 CTE：不设置超时会一直执行，用于验证超时中断确实生效
RUNAWAY_SQL = (
    "WITH RECURSIVE counter(x) AS ("
    "SELECT 1 UNION ALL SELECT x + 1 FROM counter"
    ") SELECT COUNT(*) FROM counter"
)

# 有界递归 CTE：用于验证"关闭超时后查询可正常完成"
FINITE_RECURSION_SQL = (
    "WITH RECURSIVE counter(x) AS ("
    "SELECT 1 UNION ALL SELECT x + 1 FROM counter WHERE x < 200000"
    ") SELECT COUNT(*) FROM counter"
)

CUSTOMER_COUNT = 3


class TestResolveDatabasePath:
    """db_id 到 SQLite 文件路径的解析。"""

    def test_resolves_existing_database(self, sample_db: Path, db_config: DatabaseConfig):
        assert resolve_database_path("shop", config=db_config) == sample_db

    def test_strips_surrounding_whitespace(self, sample_db: Path, db_config: DatabaseConfig):
        assert resolve_database_path("  shop  ", config=db_config) == sample_db

    def test_honours_custom_path_template(self, tmp_path: Path, sample_db: Path):
        flat_dir = tmp_path / "flat"
        flat_dir.mkdir()
        target = flat_dir / "shop.sqlite"
        target.write_bytes(sample_db.read_bytes())

        config = DatabaseConfig(
            database_dir=flat_dir,
            path_template="{dir}/{db_id}.sqlite",
            query_timeout=1.0,
        )
        assert resolve_database_path("shop", config=config) == target

    @pytest.mark.parametrize(
        "db_id",
        [
            "",          # 空串
            "   ",       # 纯空白
            ".",         # 当前目录
            "..",        # 上级目录
            "../shop",   # 路径穿越
            "nested/shop",
            "/absolute/path",
            123,         # 非字符串
            None,
        ],
    )
    def test_rejects_invalid_db_id(self, db_config: DatabaseConfig, db_id):
        with pytest.raises(ValueError):
            resolve_database_path(db_id, config=db_config)

    def test_missing_database_raises_not_found(self, db_config: DatabaseConfig):
        with pytest.raises(DatabaseNotFoundError) as excinfo:
            resolve_database_path("not_exists", config=db_config)
        # 同时应满足文件不存在的语义，便于上层按 FileNotFoundError 处理
        assert isinstance(excinfo.value, FileNotFoundError)

    def test_missing_database_dir_raises_config_error(self, tmp_path: Path):
        config = DatabaseConfig(
            database_dir=tmp_path / "missing_dir",
            path_template="{dir}/{db_id}/{db_id}.sqlite",
            query_timeout=1.0,
        )
        with pytest.raises(DatabaseConfigError):
            resolve_database_path("shop", config=config)


class TestConnectDatabase:
    """只读连接的建立、基本可用性与错误转换。"""

    def test_returns_usable_connection(self, sample_db: Path):
        connection = connect_database(sample_db)
        try:
            assert isinstance(connection, SQLiteConnection)
            assert isinstance(connection, sqlite3.Connection)
            rows = connection.execute("SELECT name FROM customers ORDER BY id").fetchall()
            assert rows == [("Ann",), ("Bob",), ("Cy",)]
        finally:
            connection.close()

    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO customers (id, name, city) VALUES (99, 'X', 'Y')",
            "UPDATE customers SET city = 'X'",
            "DELETE FROM customers",
            "CREATE TABLE evil (x INTEGER)",
            "DROP TABLE customers",
        ],
    )
    def test_read_only_connection_rejects_writes(self, sample_db: Path, sql: str):
        connection = connect_database(sample_db)
        try:
            # mode=ro 由 SQLite 内核拦截，与应用层 SQL 白名单互为兜底
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                connection.execute(sql)
            # 写操作失败后数据保持不变
            assert connection.execute("SELECT COUNT(*) FROM customers").fetchone() == (
                CUSTOMER_COUNT,
            )
        finally:
            connection.close()

    def test_missing_file_raises_not_found(self, tmp_path: Path):
        with pytest.raises(DatabaseNotFoundError) as excinfo:
            connect_database(tmp_path / "missing.sqlite")
        assert isinstance(excinfo.value, FileNotFoundError)

    def test_directory_path_raises_not_found(self, tmp_path: Path):
        with pytest.raises(DatabaseNotFoundError):
            connect_database(tmp_path)

    def test_corrupt_file_raises_connection_error(self, corrupt_db: Path):
        # 损坏文件在 connect_database 的自检阶段就会暴露，
        # 而不是等 Agent 真正执行 SQL 时才报错
        with pytest.raises(DatabaseConnectionError) as excinfo:
            connect_database(corrupt_db)
        assert "不可用" in str(excinfo.value)

    def test_locked_database_raises_connection_error(self, sample_db: Path):
        holder = sqlite3.connect(sample_db)
        holder.execute("BEGIN EXCLUSIVE")
        try:
            with pytest.raises(DatabaseConnectionError) as excinfo:
                connect_database(sample_db, query_timeout=0.1)
            assert "锁定" in str(excinfo.value)
        finally:
            holder.rollback()
            holder.close()

    def test_cursor_factory_can_be_overridden(self, sample_db: Path):
        connection = connect_database(sample_db)
        try:
            cursor = connection.cursor(sqlite3.Cursor)
            assert type(cursor) is sqlite3.Cursor
            assert cursor.execute("SELECT COUNT(*) FROM customers").fetchone() == (
                CUSTOMER_COUNT,
            )
        finally:
            connection.close()


class TestQueryTimeout:
    """单条 SQL 的执行超时控制。"""

    def test_runaway_query_is_interrupted(self, sample_db: Path):
        connection = connect_database(sample_db, query_timeout=0.05)
        try:
            with pytest.raises(QueryTimeoutError) as excinfo:
                connection.execute(RUNAWAY_SQL)
            assert "超时" in str(excinfo.value)
            # 超时异常应兼容 SQLite 的 OperationalError 语义
            assert isinstance(excinfo.value, sqlite3.OperationalError)
            # 中断后连接仍可复用，且下一次查询会重置计时器
            assert connection.execute("SELECT 1").fetchone() == (1,)
        finally:
            connection.close()

    def test_timeout_from_config(self, sample_db: Path, db_config: DatabaseConfig):
        config = replace(db_config, query_timeout=0.05)
        connection = connect_database(sample_db, config=config)
        try:
            with pytest.raises(QueryTimeoutError):
                connection.execute(RUNAWAY_SQL)
        finally:
            connection.close()

    def test_explicit_timeout_overrides_config(
        self, sample_db: Path, db_config: DatabaseConfig
    ):
        config = replace(db_config, query_timeout=60.0)
        connection = connect_database(sample_db, query_timeout=0.05, config=config)
        try:
            with pytest.raises(QueryTimeoutError):
                connection.execute(RUNAWAY_SQL)
        finally:
            connection.close()

    @pytest.mark.parametrize("timeout", [0, -1])
    def test_non_positive_timeout_disables_limit(self, sample_db: Path, timeout: int):
        connection = connect_database(sample_db, query_timeout=timeout)
        try:
            assert connection.execute(FINITE_RECURSION_SQL).fetchone() == (200000,)
        finally:
            connection.close()


class TestDatabaseConnectionContextManager:
    """``database_connection`` 上下文管理器的开闭行为。"""

    def test_opens_and_closes_connection(self, db_config: DatabaseConfig):
        with database_connection("shop", config=db_config) as connection:
            assert connection.execute("SELECT 1").fetchone() == (1,)

        # 退出 with 后连接必须已关闭
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

    def test_closes_connection_when_body_raises(self, db_config: DatabaseConfig):
        captured: list[SQLiteConnection] = []
        with pytest.raises(RuntimeError, match="boom"):
            with database_connection("shop", config=db_config) as connection:
                captured.append(connection)
                raise RuntimeError("boom")

        with pytest.raises(sqlite3.ProgrammingError):
            captured[0].execute("SELECT 1")

    def test_unknown_db_id_raises_on_enter(self, db_config: DatabaseConfig):
        with pytest.raises(DatabaseNotFoundError):
            with database_connection("not_exists", config=db_config):
                pass


class TestRealSpiderDatabase:
    """默认配置下真实 Spider 数据的冒烟测试（数据缺失时跳过）。"""

    def test_resolve_default_config(self, academic_db_path: Path):
        assert resolve_database_path("academic") == academic_db_path

    def test_query_real_database(self, academic_db_path: Path):
        connection = connect_database(academic_db_path)
        try:
            tables = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                )
            ]
            assert tables
        finally:
            connection.close()
