"""SQLite 数据库访问层。

负责根据 db_id 定位 Spider 数据集中的 SQLite 文件，并以只读方式建立连接。
"""

import sqlite3
import time
from pathlib import Path

# 项目根目录（src/database/connection.py -> 项目根）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Spider 数据库文件根目录
DATABASE_DIR = PROJECT_ROOT / "data" / "raw" / "database"


class DBNotFoundError(Exception):
    """指定的 db_id 不存在或缺少对应的 .sqlite 文件。"""


def resolve_db_path(db_id: str, database_dir: Path = DATABASE_DIR) -> Path:
    """根据 db_id 定位 SQLite 文件路径。

    数据目录结构：data/raw/database/<db_id>/<db_id>.sqlite

    Args:
        db_id: 数据库 ID，例如 "inn_1"。
        database_dir: 数据库根目录，默认为项目内 data/raw/database。

    Returns:
        对应的 .sqlite 文件路径。

    Raises:
        DBNotFoundError: db_id 不存在、不是目录，或缺少 <db_id>.sqlite 文件。
    """
    if not db_id or not isinstance(db_id, str):
        raise DBNotFoundError(f"非法的 db_id: {db_id!r}")

    db_dir = database_dir / db_id
    if not db_dir.is_dir():
        raise DBNotFoundError(
            f"数据库 {db_id!r} 不存在，目录未找到: {db_dir}。"
            f"可用数据库示例: {sorted(p.name for p in database_dir.glob('*'))[:5]}"
        )

    db_path = db_dir / f"{db_id}.sqlite"
    if not db_path.is_file():
        raise DBNotFoundError(f"数据库 {db_id!r} 缺少 SQLite 文件: {db_path}")

    return db_path


def _install_timeout(conn: sqlite3.Connection, timeout: float) -> None:
    """通过 progress_handler 实现语句级执行超时。

    SQLite 本身不支持 SELECT 语句超时（timeout 参数只作用于锁等待），
    这里在虚拟机每执行若干步时检查耗时，超时则中断语句并抛出
    sqlite3.OperationalError("interrupted")。
    """
    deadline = time.monotonic() + timeout

    def _check() -> int:
        # 返回非 0 值会让 SQLite 中断当前语句
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_check, 1000)


def connect_sqlite(
    db_path: Path | str,
    timeout: float = 30.0,
    row_factory: type | None = sqlite3.Row,
) -> sqlite3.Connection:
    """以只读模式打开 SQLite 文件并返回 Connection。

    Args:
        db_path: SQLite 文件路径。
        timeout: SQL 执行超时秒数；锁等待与语句执行共用该上限。
        row_factory: 行工厂，默认 sqlite3.Row（可按列名取值），传 None 使用默认元组。

    Returns:
        只读的 sqlite3.Connection 对象，可直接 execute 执行 SQL。
    """
    path = Path(db_path)
    if not path.is_file():
        raise DBNotFoundError(f"SQLite 文件不存在: {path}")

    # 使用 URI 只读模式打开，防止任何写操作破坏原始数据
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout)
    if row_factory is not None:
        conn.row_factory = row_factory
    _install_timeout(conn, timeout)
    return conn


def close_connection(conn: sqlite3.Connection | None) -> None:
    """安全关闭连接；未打开或已关闭时静默处理。"""
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass


class SQLiteDB:
    """db_id 级别的只读数据库会话，支持上下文管理器以正确关闭连接。

    用法:
        with SQLiteDB("inn_1") as db:
            rows = db.conn.execute("SELECT * FROM customers LIMIT 5").fetchall()
    """

    def __init__(self, db_id: str, timeout: float = 30.0):
        self.db_id = db_id
        self.timeout = timeout
        self.db_path = resolve_db_path(db_id)
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        """懒加载的只读 Connection。"""
        if self._conn is None:
            self._conn = connect_sqlite(self.db_path, timeout=self.timeout)
        return self._conn

    def execute(self, sql: str, params: tuple = ()) -> list:
        """执行只读 SQL 并返回全部结果行。"""
        return self.conn.execute(sql, params).fetchall()

    def close(self) -> None:
        close_connection(self._conn)
        self._conn = None

    def __enter__(self) -> "SQLiteDB":
        _ = self.conn
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def create_connection(db_id: str, timeout: float = 30.0) -> sqlite3.Connection:
    """一步到位：输入 db_id，返回可执行 SQL 的只读 Connection。

    Raises:
        DBNotFoundError: db_id 不存在。
    """
    return connect_sqlite(resolve_db_path(db_id), timeout=timeout)
