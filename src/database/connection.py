"""SQLite 数据库访问层。

职责：
- 根据 ``db_id`` 定位 Spider 目录下的 SQLite 文件；
- 建立只读连接（``mode=ro``），避免执行工具意外修改数据；
- 限制单条 SQL 的执行时长，防止慢查询阻塞 Agent；
- 提供可自动关闭连接的上文管理器。

典型用法::

    from src.database.connection import database_connection

    with database_connection("academic") as conn:
        rows = conn.execute("SELECT * FROM student LIMIT 5").fetchall()
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# 项目根目录：src/database/connection.py -> src/database -> src -> 项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Spider 数据库默认目录：data/raw/database/<db_id>/<db_id>.sqlite
DEFAULT_DATABASE_DIR = PROJECT_ROOT / "data" / "raw" / "database"
# 单条 SQL 的默认执行超时（秒）
DEFAULT_QUERY_TIMEOUT = 30.0
# SQLite 虚拟机的进度回调间隔（指令数），越小超时越灵敏、开销略大
_PROGRESS_HANDLER_STEPS = 1000


class DatabaseNotFoundError(FileNotFoundError):
    """db_id 非法或对应的数据库文件不存在。"""


class QueryTimeoutError(sqlite3.OperationalError):
    """SQL 执行时间超过限制，已被中止。"""


def resolve_database_path(
    db_id: str,
    database_dir: str | Path = DEFAULT_DATABASE_DIR,
) -> Path:
    """根据 db_id 定位 SQLite 文件路径。

    Spider 的数据布局为 ``<database_dir>/<db_id>/<db_id>.sqlite``。

    Args:
        db_id: 数据库标识，例如 ``"academic"``。
        database_dir: 数据库根目录，默认 ``data/raw/database``。

    Returns:
        已存在的 SQLite 文件路径。

    Raises:
        ValueError: db_id 为空或包含路径分隔符等非法字符。
        DatabaseNotFoundError: 对应的库文件不存在。
    """
    if not isinstance(db_id, str) or not db_id.strip():
        raise ValueError(f"db_id 必须是非空字符串，收到: {db_id!r}")

    db_id = db_id.strip()
    # 只允许单个目录名，防止 ".."、绝对路径等穿越到数据库目录之外
    if db_id in {".", ".."} or Path(db_id).name != db_id:
        raise ValueError(f"非法的 db_id: {db_id!r}")

    db_path = Path(database_dir) / db_id / f"{db_id}.sqlite"
    if not db_path.is_file():
        raise DatabaseNotFoundError(f"未找到 db_id={db_id!r} 对应的数据库文件: {db_path}")
    return db_path


def _run_with_timeout(connection: "SQLiteConnection", func, *args):
    """执行一次 SQL 调用：执行前重置计时器，超时中止后转换为明确的异常。"""
    connection._reset_query_deadline()
    try:
        return func(*args)
    except sqlite3.OperationalError as exc:
        # 进度回调返回非 0 时 SQLite 只会抛出 "interrupted"，
        # 这里结合截止时间把它转换成可读的超时异常
        if connection._query_expired() and "interrupted" in str(exc).lower():
            raise QueryTimeoutError(
                f"SQL 执行超时（超过 {connection._timeout_seconds:g} 秒），已中止"
            ) from exc
        raise


class _TimeoutCursor(sqlite3.Cursor):
    """每次执行语句前重置超时计时器的游标。"""

    def execute(self, sql, parameters=()):  # noqa: ANN001
        return _run_with_timeout(self.connection, super().execute, sql, parameters)

    def executemany(self, sql, seq_of_parameters):  # noqa: ANN001
        return _run_with_timeout(
            self.connection, super().executemany, sql, seq_of_parameters
        )

    def executescript(self, sql_script):  # noqa: ANN001
        return _run_with_timeout(
            self.connection, super().executescript, sql_script
        )


class SQLiteConnection(sqlite3.Connection):
    """带查询超时控制的 SQLite 连接（默认以只读方式打开）。"""

    _timeout_seconds: float
    _query_deadline: float | None

    def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kwargs)
        self._timeout_seconds = DEFAULT_QUERY_TIMEOUT
        self._query_deadline = None

    def cursor(self, factory=None):  # noqa: ANN001, ANN201
        return super().cursor(factory or _TimeoutCursor)

    def execute(self, sql, parameters=()):  # noqa: ANN001, ANN201
        return _run_with_timeout(self, super().execute, sql, parameters)

    def executemany(self, sql, seq_of_parameters):  # noqa: ANN001, ANN201
        return _run_with_timeout(self, super().executemany, sql, seq_of_parameters)

    def executescript(self, sql_script):  # noqa: ANN001, ANN201
        return _run_with_timeout(self, super().executescript, sql_script)

    def set_query_timeout(self, seconds: float) -> None:
        """设置单条 SQL 允许执行的最长时间；``seconds <= 0`` 表示不限制。"""
        self._timeout_seconds = float(seconds)
        self._query_deadline = None
        if self._timeout_seconds > 0:
            self.set_progress_handler(self._check_timeout, _PROGRESS_HANDLER_STEPS)
        else:
            self.set_progress_handler(None, 0)

    def _reset_query_deadline(self) -> None:
        if self._timeout_seconds > 0:
            self._query_deadline = time.monotonic() + self._timeout_seconds
        else:
            self._query_deadline = None

    def _query_expired(self) -> bool:
        return self._query_deadline is not None and time.monotonic() > self._query_deadline

    def _check_timeout(self) -> int:
        # SQLite 每执行 _PROGRESS_HANDLER_STEPS 条指令回调一次，返回非 0 即中止当前语句
        return 1 if self._query_expired() else 0


def connect_database(
    db_path: str | Path,
    *,
    query_timeout: float = DEFAULT_QUERY_TIMEOUT,
) -> SQLiteConnection:
    """以只读方式连接指定 SQLite 文件。

    Args:
        db_path: SQLite 文件路径，一般由 :func:`resolve_database_path` 得到。
        query_timeout: 单条 SQL 的执行超时（秒），同时用作等待文件锁的超时。

    Returns:
        可直接执行 SQL 的 :class:`SQLiteConnection`，使用完毕后应调用 ``close()``，
        或改用 :func:`database_connection` 自动关闭。

    Raises:
        DatabaseNotFoundError: 文件不存在。
        QueryTimeoutError: SQL 执行超时。
    """
    path = Path(db_path)
    if not path.is_file():
        raise DatabaseNotFoundError(f"数据库文件不存在: {path}")

    # 只读 URI：SQLite 会拒绝一切写操作，也不会创建不存在的文件
    uri = path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(
        uri,
        uri=True,
        timeout=query_timeout,
        factory=SQLiteConnection,
    )
    connection.set_query_timeout(query_timeout)
    return connection


@contextmanager
def database_connection(
    db_id: str,
    *,
    database_dir: str | Path = DEFAULT_DATABASE_DIR,
    query_timeout: float = DEFAULT_QUERY_TIMEOUT,
) -> Iterator[SQLiteConnection]:
    """按 db_id 打开只读连接，退出上下文时自动关闭。

    Example:
        >>> with database_connection("academic") as conn:
        ...     conn.execute("SELECT COUNT(*) FROM student").fetchone()
    """
    connection = connect_database(
        resolve_database_path(db_id, database_dir),
        query_timeout=query_timeout,
    )
    try:
        yield connection
    finally:
        connection.close()
