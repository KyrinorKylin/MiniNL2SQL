"""SQL 执行工具异常路径测试（阶段 1 第四部分）。

目标：验证任意执行失败都能返回**结构化错误**，而不是抛出异常或返回半成品结果。

覆盖维度：

- 失败输出契约：``full_result`` 为 None，``observation`` 的 success/shape/columns/
  rows/error/truncated/max_rows/notice 全部固定，且可 JSON 序列化；
- 五个执行阶段的错误映射：SQL 安全检查、数据库定位、数据库连接、SQL 执行、结果处理；
- 错误类型：SQLSyntaxError、SQLPermissionError、DatabaseNotFound、
  DatabaseConnectionError、TableNotFound、ColumnNotFound、SQLTimeoutError、
  SQLExecutionError、InternalError；
- 防御纵深：首关键字白名单被 ``WITH ... DELETE`` 绕过时，由只读连接兜底为
  SQLPermissionError，且数据不被修改。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

import src.tools.execute_sql as execute_sql_module
from src.tools.execute_sql import execute_sql
from src.utils.config import ConfigError, DatabaseConfig
from src.utils.errors import ErrorType

RUNAWAY_SQL = (
    "WITH RECURSIVE counter(x) AS ("
    "SELECT 1 UNION ALL SELECT x + 1 FROM counter"
    ") SELECT COUNT(*) FROM counter"
)

VALID_ERROR_TYPES = {item.value for item in ErrorType}


def assert_failure(result: dict, expected_type: str, *, max_rows: int | None = None) -> dict:
    """统一校验失败输出契约，返回 observation 方便追加断言。"""
    assert result["full_result"] is None

    observation = result["observation"]
    # observation 的键集合是 Agent 消费契约的一部分，不能被随意增删
    assert set(observation) == {
        "success",
        "shape",
        "columns",
        "rows",
        "error",
        "truncated",
        "max_rows",
        "notice",
    }
    assert observation["success"] is False
    assert observation["shape"] == [0, 0]
    assert observation["columns"] == []
    assert observation["rows"] == []
    assert observation["truncated"] is False
    assert observation["notice"] == "查询失败"

    error = observation["error"]
    assert set(error) == {"type", "message"}
    assert error["type"] in VALID_ERROR_TYPES
    assert error["type"] == expected_type
    assert isinstance(error["message"], str) and error["message"].strip()
    # 错误信息直接作为模型输入，不能带 Python 堆栈噪音
    assert "Traceback" not in error["message"]
    assert 'File "' not in error["message"]

    if max_rows is not None:
        assert observation["max_rows"] == max_rows

    json.dumps(result, ensure_ascii=False)
    return observation


@pytest.fixture
def corrupt_db_config(tmp_path: Path) -> DatabaseConfig:
    """指向一个内容非法的 SQLite 文件。"""
    db_dir = tmp_path / "database"
    broken = db_dir / "broken" / "broken.sqlite"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"this is not a sqlite database\n" * 32)
    return DatabaseConfig(
        database_dir=db_dir,
        path_template="{dir}/{db_id}/{db_id}.sqlite",
        query_timeout=5.0,
    )


@pytest.fixture
def missing_dir_config(tmp_path: Path) -> DatabaseConfig:
    """指向不存在的数据库根目录。"""
    return DatabaseConfig(
        database_dir=tmp_path / "missing_dir",
        path_template="{dir}/{db_id}/{db_id}.sqlite",
        query_timeout=1.0,
    )


@pytest.fixture
def short_timeout_config(db_config: DatabaseConfig) -> DatabaseConfig:
    """把查询与锁等待超时压到 0.05 秒，便于稳定触发超时。"""
    return replace(db_config, query_timeout=0.05)


@pytest.fixture
def locked_db(sample_db: Path):
    """持有独占锁的样例库，模拟数据库被其他进程锁定的场景。"""
    holder = sqlite3.connect(sample_db)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        yield sample_db
    finally:
        holder.rollback()
        holder.close()


class _FakeCursor:
    def __init__(self, *, fail_at: str = "fetchall", error: BaseException | None = None):
        self._fail_at = fail_at
        self._error = error
        self.description = (("value",),)

    def execute(self, sql):  # noqa: ANN001
        if self._fail_at == "execute":
            raise self._error

    def fetchall(self):
        if self._fail_at == "fetchall":
            raise self._error
        return [[1]]


class _FakeConnection:
    def __init__(self, cursor: _FakeCursor):
        self._cursor = cursor
        self.closed = False

    def cursor(self):
        return self._cursor

    def close(self):
        self.closed = True


def _patch_connection(monkeypatch: pytest.MonkeyPatch, cursor: _FakeCursor) -> _FakeConnection:
    connection = _FakeConnection(cursor)
    monkeypatch.setattr(
        execute_sql_module, "connect_database", lambda *args, **kwargs: connection
    )
    return connection


class TestFailureContract:
    """失败输出的统一契约。"""

    def test_failure_fields_and_message_quality(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop", "SELECT * FROM no_such_table", max_rows=7, config=db_config
        )

        observation = assert_failure(result, "TableNotFound", max_rows=7)
        assert "no such table" in observation["error"]["message"].lower()


class TestSafetyCheckErrors:
    """阶段 1：SQL 语句安全检查。"""

    WRITE_SQLS = [
        "INSERT INTO customers VALUES (9, 'X', 'Y')",
        "update customers set city = 'X'",
        "Delete From customers",
        "REPLACE INTO customers VALUES (9, 'X', 'Y')",
        "DROP TABLE customers",
        "ALTER TABLE customers ADD COLUMN x TEXT",
        "CREATE TABLE evil (x INTEGER)",
        "ATTACH DATABASE ':memory:' AS m",
        "DETACH DATABASE m",
        "PRAGMA journal_mode = DELETE",
        "VACUUM",
        "REINDEX",
        "ANALYZE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT sp",
        "RELEASE sp",
        "END",
    ]

    @pytest.mark.parametrize("sql", WRITE_SQLS)
    def test_write_statements_are_rejected_before_database_access(
        self, db_config: DatabaseConfig, sql: str
    ):
        # db_id 故意不存在：若安全检查晚于数据库定位，会得到 DatabaseNotFound
        result = execute_sql("missing_db", sql, max_rows=7, config=db_config)

        assert_failure(result, "SQLPermissionError", max_rows=7)

    @pytest.mark.parametrize(
        "sql",
        [
            "  \n-- 行注释\n/* 块注释 */\n DELETE FROM customers",
            "-- 注释\n\tInsert INTO customers VALUES (9, 'X', 'Y')",
        ],
    )
    def test_leading_comments_do_not_bypass_write_detection(
        self, db_config: DatabaseConfig, sql: str
    ):
        assert_failure(
            execute_sql("shop", sql, config=db_config), "SQLPermissionError"
        )

    @pytest.mark.parametrize(
        "sql",
        [
            pytest.param("", id="empty"),
            pytest.param("   ", id="whitespace"),
            pytest.param("\n\t", id="newline_tab"),
            pytest.param("-- only comment", id="line_comment_only"),
            pytest.param("/* only block */", id="block_comment_only"),
            pytest.param("-- unterminated", id="unterminated_line_comment"),
            pytest.param("/* unterminated", id="unterminated_block_comment"),
            pytest.param(None, id="none"),
            pytest.param(123, id="int"),
            pytest.param(b"SELECT 1", id="bytes"),
            pytest.param(["SELECT 1"], id="list"),
        ],
    )
    def test_blank_or_non_string_sql_is_syntax_error(
        self, db_config: DatabaseConfig, sql
    ):
        assert_failure(execute_sql("shop", sql, config=db_config), "SQLSyntaxError")

    @pytest.mark.parametrize(
        "sql",
        [
            pytest.param("SELEC * FROM customers", id="misspelled_select"),
            pytest.param("SHOW TABLES", id="show"),
            pytest.param("DESCRIBE customers", id="describe"),
            pytest.param("USE shop", id="use"),
            pytest.param("CALL something()", id="call"),
        ],
    )
    def test_unsupported_first_keyword_is_syntax_error(
        self, db_config: DatabaseConfig, sql: str
    ):
        assert_failure(execute_sql("shop", sql, config=db_config), "SQLSyntaxError")

    @pytest.mark.parametrize("sql", ["insert ...", "InSeRt ...", "dRoP ..."])
    def test_write_keyword_detection_is_case_insensitive(
        self, db_config: DatabaseConfig, sql: str
    ):
        assert_failure(execute_sql("shop", sql, config=db_config), "SQLPermissionError")

    def test_allowed_keyword_is_case_insensitive(self, db_config: DatabaseConfig):
        result = execute_sql("shop", "SeLeCt 1 AS v", config=db_config)
        assert result["observation"]["success"] is True
        assert result["observation"]["rows"] == [[1]]

    def test_blank_sql_is_checked_before_database_access(self, db_config: DatabaseConfig):
        assert_failure(
            execute_sql("missing_db", "   ", config=db_config), "SQLSyntaxError"
        )


class TestDatabaseLocateErrors:
    """阶段 2：数据库定位。"""

    @pytest.mark.parametrize(
        "db_id",
        [
            pytest.param("", id="empty"),
            pytest.param("   ", id="whitespace"),
            pytest.param(".", id="dot"),
            pytest.param("..", id="dotdot"),
            pytest.param("../shop", id="parent_traversal"),
            pytest.param("nested/shop", id="sub_path"),
            pytest.param("/absolute/path", id="absolute"),
            pytest.param(123, id="int"),
            pytest.param(None, id="none"),
        ],
    )
    def test_invalid_db_id_is_database_not_found(
        self, db_config: DatabaseConfig, db_id
    ):
        assert_failure(
            execute_sql(db_id, "SELECT 1", config=db_config), "DatabaseNotFound"
        )

    def test_missing_database_is_database_not_found(self, db_config: DatabaseConfig):
        observation = assert_failure(
            execute_sql("not_exists", "SELECT 1", config=db_config),
            "DatabaseNotFound",
        )
        assert "未找到" in observation["error"]["message"]

    def test_missing_database_dir_is_internal_error(
        self, missing_dir_config: DatabaseConfig
    ):
        observation = assert_failure(
            execute_sql("shop", "SELECT 1", config=missing_dir_config),
            "InternalError",
        )
        assert "目录不存在" in observation["error"]["message"]


class TestDatabaseConnectErrors:
    """阶段 3：数据库连接。"""

    def test_corrupt_database_is_connection_error(
        self, corrupt_db_config: DatabaseConfig
    ):
        observation = assert_failure(
            execute_sql("broken", "SELECT 1", config=corrupt_db_config),
            "DatabaseConnectionError",
        )
        assert "不可用" in observation["error"]["message"]

    def test_locked_database_is_connection_error(
        self, locked_db, short_timeout_config: DatabaseConfig
    ):
        observation = assert_failure(
            execute_sql("shop", "SELECT 1", config=short_timeout_config),
            "DatabaseConnectionError",
        )
        assert "锁定" in observation["error"]["message"]

    def test_missing_file_at_connect_stage_is_not_found(
        self,
        db_config: DatabaseConfig,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # 定位成功、连接前文件消失：模拟竞争条件，验证阶段 3 的兜底映射
        monkeypatch.setattr(
            execute_sql_module,
            "resolve_database_path",
            lambda db_id, config=None: tmp_path / "gone.sqlite",
        )
        assert_failure(
            execute_sql("shop", "SELECT 1", config=db_config), "DatabaseNotFound"
        )


class TestExecuteStageErrors:
    """阶段 4：SQL 执行。"""

    @pytest.mark.parametrize(
        "sql",
        [
            pytest.param("SELECT * FORM customers", id="misspelled_from"),
            pytest.param("SELECT FROM WHERE", id="missing_expression"),
            pytest.param("SELECT 1 +", id="incomplete_input"),
            pytest.param("SELECT 1 FROM", id="incomplete_from"),
            pytest.param("SELECT @", id="unrecognized_token"),
        ],
    )
    def test_syntax_errors(self, db_config: DatabaseConfig, sql: str):
        observation = assert_failure(
            execute_sql("shop", sql, config=db_config), "SQLSyntaxError"
        )
        message = observation["error"]["message"].lower()
        assert any(
            token in message
            for token in ("syntax error", "incomplete input", "unrecognized token")
        )

    def test_missing_table(self, db_config: DatabaseConfig):
        observation = assert_failure(
            execute_sql("shop", "SELECT * FROM no_such_table", config=db_config),
            "TableNotFound",
        )
        assert "no such table" in observation["error"]["message"].lower()

    def test_missing_column(self, db_config: DatabaseConfig):
        observation = assert_failure(
            execute_sql("shop", "SELECT no_such_column FROM customers", config=db_config),
            "ColumnNotFound",
        )
        assert "no such column" in observation["error"]["message"].lower()

    @pytest.mark.parametrize(
        "sql",
        [
            pytest.param(
                "SELECT id FROM customers a JOIN orders b ON a.id = b.customer_id",
                id="ambiguous_column",
            ),
            pytest.param("SELECT no_such_function(1)", id="no_such_function"),
            pytest.param("SELECT abs(-9223372036854775808)", id="integer_overflow"),
            pytest.param(
                "SELECT 1; DELETE FROM customers", id="multiple_statements"
            ),
        ],
    )
    def test_other_execution_errors_are_sql_execution_error(
        self, db_config: DatabaseConfig, sql: str
    ):
        assert_failure(
            execute_sql("shop", sql, config=db_config), "SQLExecutionError"
        )

    def test_with_write_bypasses_keyword_check_but_is_blocked_by_readonly(
        self, db_config: DatabaseConfig
    ):
        # WITH 是允许的首关键字，但内部 DELETE 会在只读连接上被内核拒绝
        result = execute_sql(
            "shop",
            "WITH target AS (SELECT id FROM customers) "
            "DELETE FROM customers WHERE id IN (SELECT id FROM target)",
            config=db_config,
        )
        assert_failure(result, "SQLPermissionError")

        # 数据必须保持不变
        check = execute_sql("shop", "SELECT COUNT(*) FROM customers", config=db_config)
        assert check["observation"]["rows"] == [[3]]

    def test_runaway_query_times_out(self, short_timeout_config: DatabaseConfig):
        observation = assert_failure(
            execute_sql("shop", RUNAWAY_SQL, config=short_timeout_config),
            "SQLTimeoutError",
        )
        assert "超时" in observation["error"]["message"]

    def test_connection_is_usable_after_execution_error(
        self, db_config: DatabaseConfig
    ):
        assert_failure(
            execute_sql("shop", "SELECT * FORM customers", config=db_config),
            "SQLSyntaxError",
        )

        result = execute_sql("shop", "SELECT COUNT(*) FROM customers", config=db_config)
        assert result["observation"]["success"] is True
        assert result["observation"]["rows"] == [[3]]


class TestResultProcessingErrors:
    """阶段 5：结果处理（用假连接注入异常，验证阶段映射与连接关闭）。"""

    def test_fetch_error_is_sql_execution_error(
        self, db_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cursor = _FakeCursor(error=sqlite3.OperationalError("fetch failed"))
        connection = _patch_connection(monkeypatch, cursor)

        result = execute_sql("shop", "SELECT 1", config=db_config)

        observation = assert_failure(result, "SQLExecutionError")
        assert "fetch failed" in observation["error"]["message"]
        assert connection.closed is True

    def test_fetch_python_error_is_internal_error(
        self, db_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cursor = _FakeCursor(error=RuntimeError("unexpected"))
        connection = _patch_connection(monkeypatch, cursor)

        result = execute_sql("shop", "SELECT 1", config=db_config)

        observation = assert_failure(result, "InternalError")
        assert "unexpected" in observation["error"]["message"]
        assert connection.closed is True

    def test_execute_python_error_is_internal_error(
        self, db_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cursor = _FakeCursor(fail_at="execute", error=RuntimeError("execute boom"))
        connection = _patch_connection(monkeypatch, cursor)

        result = execute_sql("shop", "SELECT 1", config=db_config)

        observation = assert_failure(result, "InternalError")
        assert "execute boom" in observation["error"]["message"]
        assert connection.closed is True


class TestInternalErrors:
    """配置与参数层面的内部错误。"""

    def test_tool_config_failure_is_internal_error(
        self, db_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
    ):
        def _broken_config():
            raise ConfigError("配置读取失败")

        monkeypatch.setattr(execute_sql_module, "load_sql_tool_config", _broken_config)

        result = execute_sql("shop", "SELECT 1", config=db_config)

        observation = assert_failure(result, "InternalError", max_rows=0)
        assert "配置读取失败" in observation["error"]["message"]

    @pytest.mark.parametrize("bad_max_rows", [0, -1, True, 1.5, "10"])
    def test_invalid_max_rows_is_internal_error(
        self, db_config: DatabaseConfig, bad_max_rows
    ):
        result = execute_sql(
            "shop", "SELECT 1", max_rows=bad_max_rows, config=db_config
        )

        assert_failure(result, "InternalError", max_rows=0)


class TestClassificationBranches:
    """SQLite 报错文本到错误类型的规则分支。"""

    @pytest.mark.parametrize(
        ("sqlite_message", "expected_type", "expected_text"),
        [
            pytest.param("interrupted", "SQLTimeoutError", "超时", id="interrupted"),
            pytest.param(
                "database is locked", "SQLTimeoutError", "locked", id="locked"
            ),
            pytest.param(
                "attempt to write a readonly database",
                "SQLPermissionError",
                "readonly",
                id="readonly",
            ),
            pytest.param(
                "not authorized", "SQLPermissionError", "not authorized", id="not_authorized"
            ),
        ],
    )
    def test_execute_error_message_rules(
        self,
        db_config: DatabaseConfig,
        monkeypatch: pytest.MonkeyPatch,
        sqlite_message: str,
        expected_type: str,
        expected_text: str,
    ):
        cursor = _FakeCursor(
            fail_at="execute", error=sqlite3.OperationalError(sqlite_message)
        )
        connection = _patch_connection(monkeypatch, cursor)

        observation = assert_failure(
            execute_sql("shop", "SELECT 1", config=db_config), expected_type
        )
        assert expected_text in observation["error"]["message"].lower()
        assert connection.closed is True

    def test_result_processing_value_error_is_internal_error(
        self, db_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
    ):
        # ValueError 在非定位/安全检查阶段应回退为 InternalError
        cursor = _FakeCursor(error=ValueError("bad result value"))
        connection = _patch_connection(monkeypatch, cursor)

        observation = assert_failure(
            execute_sql("shop", "SELECT 1", config=db_config), "InternalError"
        )
        assert "bad result value" in observation["error"]["message"]
        assert connection.closed is True


class TestUnexpectedExceptionsAreCaptured:
    """非 SQLite 的意外异常也不能泄漏，统一转为 InternalError。"""

    def test_safety_check_exception(
        self, db_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
    ):
        def _boom(sql):
            raise RuntimeError("safety stage boom")

        monkeypatch.setattr(execute_sql_module, "_ensure_query_allowed", _boom)

        observation = assert_failure(
            execute_sql("shop", "SELECT 1", config=db_config), "InternalError"
        )
        assert "safety stage boom" in observation["error"]["message"]

    def test_database_locate_exception(
        self, db_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
    ):
        def _boom(db_id, config=None):
            raise RuntimeError("locate stage boom")

        monkeypatch.setattr(execute_sql_module, "resolve_database_path", _boom)

        observation = assert_failure(
            execute_sql("shop", "SELECT 1", config=db_config), "InternalError"
        )
        assert "locate stage boom" in observation["error"]["message"]

    def test_database_connect_exception(
        self, db_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
    ):
        def _boom(*args, **kwargs):
            raise RuntimeError("connect stage boom")

        monkeypatch.setattr(execute_sql_module, "connect_database", _boom)

        observation = assert_failure(
            execute_sql("shop", "SELECT 1", config=db_config), "InternalError"
        )
        assert "connect stage boom" in observation["error"]["message"]


class TestErrorTypeCoverage:
    """对外声明的九类错误类型必须全部可达。"""

    def test_all_declared_error_types_are_reachable(
        self,
        db_config: DatabaseConfig,
        corrupt_db_config: DatabaseConfig,
        short_timeout_config: DatabaseConfig,
    ):
        calls = [
            # SQLPermissionError
            {"db_id": "shop", "sql": "DELETE FROM customers", "config": db_config},
            # SQLSyntaxError
            {"db_id": "shop", "sql": "", "config": db_config},
            # DatabaseNotFound
            {"db_id": "missing_db", "sql": "SELECT 1", "config": db_config},
            # DatabaseConnectionError
            {"db_id": "broken", "sql": "SELECT 1", "config": corrupt_db_config},
            # TableNotFound
            {"db_id": "shop", "sql": "SELECT * FROM no_such_table", "config": db_config},
            # ColumnNotFound
            {
                "db_id": "shop",
                "sql": "SELECT no_such_column FROM customers",
                "config": db_config,
            },
            # SQLTimeoutError
            {"db_id": "shop", "sql": RUNAWAY_SQL, "config": short_timeout_config},
            # SQLExecutionError
            {
                "db_id": "shop",
                "sql": "SELECT no_such_function(1)",
                "config": db_config,
            },
            # InternalError
            {"db_id": "shop", "sql": "SELECT 1", "config": db_config, "max_rows": 0},
        ]

        produced = set()
        for call in calls:
            result = execute_sql(**call)
            assert result["full_result"] is None
            produced.add(result["observation"]["error"]["type"])

        assert produced == {item.value for item in ErrorType}
