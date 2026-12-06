"""SQLite 数据库访问层。

职责：
- 从 ``configs/database.yaml`` 读取数据库目录、路径模板与执行超时；
- 根据 ``db_id`` 定位 Spider 目录下的 SQLite 文件；
- 建立只读连接（``mode=ro``），避免执行工具意外修改数据；
- 限制单条 SQL 的执行时长，防止慢查询阻塞 Agent；
- 把连接失败、库文件缺失、库文件损坏、锁等待超时统一转换为明确异常；
- 提供可自动关闭连接的上文管理器。

典型用法::

    from src.database.connection import database_connection

    with database_connection("academic") as conn:
        rows = conn.execute("SELECT * FROM author LIMIT 5").fetchall()
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import TracebackType

import yaml

# 项目根目录：src/database/connection.py -> src/database -> src -> 项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 数据库配置文件
DATABASE_CONFIG_PATH = PROJECT_ROOT / "configs" / "database.yaml"
# SQLite 虚拟机的进度回调间隔（指令数），越小超时越灵敏、开销略大
_PROGRESS_HANDLER_STEPS = 1000
# 直接构造 SQLiteConnection 时的兜底超时；正常使用会被配置覆盖
_FALLBACK_QUERY_TIMEOUT = 30.0


class DatabaseConfigError(ValueError):
    """数据库配置文件缺失、格式错误或取值非法。"""


class DatabaseConnectionError(sqlite3.Error):
    """数据库连接相关错误的基类（打开失败、文件损坏、锁等待超时等）。"""


class DatabaseNotFoundError(DatabaseConnectionError, FileNotFoundError):
    """db_id 非法或对应的数据库文件不存在。"""


class QueryTimeoutError(sqlite3.OperationalError):
    """SQL 执行时间超过限制，已被中止。"""


@dataclass(frozen=True)
class DatabaseConfig:
    """数据库访问配置，来源于 ``configs/database.yaml``。"""

    database_dir: Path
    path_template: str
    query_timeout: float


def load_database_config(
    config_path: str | Path = DATABASE_CONFIG_PATH,
) -> DatabaseConfig:
    """加载并校验数据库配置，同一进程内按路径缓存。

    Args:
        config_path: YAML 配置文件路径，默认 ``configs/database.yaml``。

    Raises:
        DatabaseConfigError: 文件缺失、不是合法 YAML 或字段取值非法。
    """
    return _load_database_config(Path(config_path).resolve())


@lru_cache(maxsize=8)
def _load_database_config(config_path: Path) -> DatabaseConfig:
    if not config_path.is_file():
        raise DatabaseConfigError(f"数据库配置文件不存在: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as file:
            raw = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise DatabaseConfigError(f"数据库配置文件解析失败: {config_path}（{exc}）") from exc

    section = raw.get("database") if isinstance(raw, dict) else None
    if not isinstance(section, dict):
        raise DatabaseConfigError(f"配置缺少顶层 `database` 段: {config_path}")

    database_dir = section.get("dir")
    path_template = section.get("path_template")
    query_timeout = section.get("query_timeout")

    if not isinstance(database_dir, str) or not database_dir.strip():
        raise DatabaseConfigError("配置项 database.dir 必须是非空字符串")
    if not isinstance(path_template, str) or not path_template.strip():
        raise DatabaseConfigError("配置项 database.path_template 必须是非空字符串")
    if not isinstance(query_timeout, (int, float)) or isinstance(query_timeout, bool):
        raise DatabaseConfigError("配置项 database.query_timeout 必须是数字")
    if query_timeout <= 0:
        raise DatabaseConfigError("配置项 database.query_timeout 必须大于 0")

    # 相对路径按项目根目录解析，避免受启动目录影响
    resolved_dir = Path(database_dir).expanduser()
    if not resolved_dir.is_absolute():
        resolved_dir = PROJECT_ROOT / resolved_dir

    try:
        formatted = path_template.format(dir=resolved_dir, db_id="__db_id__")
    except (KeyError, IndexError, ValueError) as exc:
        raise DatabaseConfigError(
            f"配置项 database.path_template 非法，仅支持 {{dir}} 与 {{db_id}} 占位符: {path_template!r}"
        ) from exc

    return DatabaseConfig(
        database_dir=resolved_dir,
        path_template=path_template,
        query_timeout=float(query_timeout),
    )


def resolve_database_path(
    db_id: str,
    *,
    config: DatabaseConfig | None = None,
) -> Path:
    """根据 db_id 定位 SQLite 文件路径。

    路径由配置项 ``path_template`` 生成，默认布局为
    ``<database.dir>/<db_id>/<db_id>.sqlite``。

    Args:
        db_id: 数据库标识，例如 ``"academic"``。
        config: 自定义配置，默认读取 ``configs/database.yaml``。

    Returns:
        已存在的 SQLite 文件路径。

    Raises:
        ValueError: db_id 为空或包含路径分隔符等非法字符。
        DatabaseNotFoundError: 对应的库文件不存在。
        DatabaseConfigError: 配置的数据库根目录不存在。
    """
    if not isinstance(db_id, str) or not db_id.strip():
        raise ValueError(f"db_id 必须是非空字符串，收到: {db_id!r}")

    db_id = db_id.strip()
    # 只允许单个目录名，防止 ".."、绝对路径等穿越到数据库目录之外
    if db_id in {".", ".."} or Path(db_id).name != db_id:
        raise ValueError(f"非法的 db_id: {db_id!r}")

    config = config or load_database_config()
    if not config.database_dir.is_dir():
        raise DatabaseConfigError(
            f"数据库根目录不存在: {config.database_dir}，请确认配置项 database.dir 或先下载 Spider 数据集"
        )

    db_path = Path(
        config.path_template.format(dir=config.database_dir, db_id=db_id)
    )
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
        return _run_with_timeout(self.connection, super().executescript, sql_script)


class SQLiteConnection(sqlite3.Connection):
    """带查询超时控制的 SQLite 连接（默认以只读方式打开）。"""

    _timeout_seconds: float
    _query_deadline: float | None

    def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kwargs)
        self._timeout_seconds = _FALLBACK_QUERY_TIMEOUT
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
    query_timeout: float | None = None,
    config: DatabaseConfig | None = None,
) -> SQLiteConnection:
    """以只读方式连接指定 SQLite 文件。

    Args:
        db_path: SQLite 文件路径，一般由 :func:`resolve_database_path` 得到。
        query_timeout: 单条 SQL 的执行超时（秒），默认取配置项 ``query_timeout``；
            同时用作等待数据库文件锁的超时。
        config: 自定义配置，默认读取 ``configs/database.yaml``。

    Returns:
        可直接执行 SQL 的 :class:`SQLiteConnection`，使用完毕后应调用 ``close()``，
        或改用 :func:`database_connection` 自动关闭。

    Raises:
        DatabaseNotFoundError: 文件不存在。
        DatabaseConnectionError: 打开失败、文件损坏或等待锁超时。
        QueryTimeoutError: SQL 执行超时。
    """
    config = config or load_database_config()
    timeout = config.query_timeout if query_timeout is None else float(query_timeout)

    path = Path(db_path)
    if not path.is_file():
        raise DatabaseNotFoundError(f"数据库文件不存在: {path}")

    # 只读 URI：SQLite 会拒绝一切写操作，也不会创建不存在的文件
    uri = path.resolve().as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(
            uri,
            uri=True,
            timeout=timeout,
            factory=SQLiteConnection,
        )
    except sqlite3.Error as exc:
        raise DatabaseConnectionError(f"打开数据库失败: {path}（{exc}）") from exc

    try:
        connection.set_query_timeout(timeout)
        # 轻量自检：文件损坏或不是 SQLite 库时在这里提前暴露，而不是等到 Agent 执行 SQL
        connection.execute("PRAGMA schema_version").fetchone()
    except sqlite3.Error as exc:
        connection.close()
        if "locked" in str(exc).lower():
            raise DatabaseConnectionError(
                f"数据库被锁定，等待 {timeout:g} 秒后仍不可用: {path}"
            ) from exc
        raise DatabaseConnectionError(
            f"数据库文件不可用（可能已损坏或不是 SQLite 数据库）: {path}（{exc}）"
        ) from exc

    return connection


class DatabaseSession:
    """按 db_id 打开只读连接的上下文管理器，退出 ``with`` 时自动关闭。

    Example:
        >>> with database_connection("academic") as conn:
        ...     conn.execute("SELECT COUNT(*) FROM author").fetchone()
    """

    def __init__(self, db_id: str, *, config: DatabaseConfig | None = None) -> None:
        self._db_id = db_id
        self._config = config
        self._connection: SQLiteConnection | None = None

    def __enter__(self) -> SQLiteConnection:
        self._connection = connect_database(
            resolve_database_path(self._db_id, config=self._config),
            config=self._config,
        )
        return self._connection

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None


def database_connection(
    db_id: str,
    *,
    config: DatabaseConfig | None = None,
) -> DatabaseSession:
    """返回按 db_id 打开只读连接的上下文管理器，退出时自动关闭。"""
    return DatabaseSession(db_id, config=config)
