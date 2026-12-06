"""统一错误处理。

错误分类（与设计稿一致）：

======================  ==================  ==========================
类型                    说明                示例
======================  ==================  ==========================
DatabaseNotFound        数据库不存在        db_id 错误
DatabaseConnectionError 数据库连接失败      文件损坏、连接异常
SQLSyntaxError          SQL 语法错误        SQL 写法错误
TableNotFound           表不存在            表名错误
ColumnNotFound          字段不存在          字段名错误
SQLPermissionError      SQL 操作不允许      INSERT、DELETE 等
SQLTimeoutError         SQL 执行超时        查询耗时过长
SQLExecutionError       其他执行错误        其他 SQLite 异常
InternalError           内部程序错误        Python 代码异常
======================  ==================  ==========================

对外统一为 ``ToolError``，``to_dict()`` 恰好输出 ``{"type": ..., "message": ...}``，
可直接放入 observation 的 ``error`` 字段。

典型用法::

    from src.utils.errors import ExecutionStage, classify_exception

    try:
        connection = connect_database(db_path)
    except Exception as exc:
        error = classify_exception(exc, ExecutionStage.DATABASE_CONNECT)
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import Enum

from src.database.connection import (
    DatabaseConnectionError,
    DatabaseNotFoundError,
    QueryTimeoutError,
)
from src.utils.config import ConfigError


class ErrorType(str, Enum):
    """对外暴露的错误类型，值即输出文本。"""

    DATABASE_NOT_FOUND = "DatabaseNotFound"
    DATABASE_CONNECTION_ERROR = "DatabaseConnectionError"
    SQL_SYNTAX_ERROR = "SQLSyntaxError"
    TABLE_NOT_FOUND = "TableNotFound"
    COLUMN_NOT_FOUND = "ColumnNotFound"
    SQL_PERMISSION_ERROR = "SQLPermissionError"
    SQL_TIMEOUT_ERROR = "SQLTimeoutError"
    SQL_EXECUTION_ERROR = "SQLExecutionError"
    INTERNAL_ERROR = "InternalError"


class ExecutionStage(str, Enum):
    """异常被捕获的执行阶段，用于按阶段选择默认错误类型。"""

    DATABASE_LOCATE = "database_locate"
    DATABASE_CONNECT = "database_connect"
    SQL_SAFETY_CHECK = "sql_safety_check"
    SQL_EXECUTE = "sql_execute"
    RESULT_PROCESSING = "result_processing"


class SQLNotAllowedError(ValueError):
    """SQL 操作不被允许（写操作等），对应 ``SQLPermissionError``。"""


@dataclass(frozen=True)
class ToolError:
    """统一错误对象；``stage`` 仅用于内部定位，不进入输出。"""

    type: ErrorType
    message: str
    stage: ExecutionStage | None = None

    def to_dict(self) -> dict[str, str]:
        return {"type": self.type.value, "message": self.message}


# SQLite 报错文本 -> 错误类型，按顺序匹配（小写子串）
_SQLITE_MESSAGE_RULES: tuple[tuple[str, ErrorType], ...] = (
    ("syntax error", ErrorType.SQL_SYNTAX_ERROR),
    # 语句不完整（如结尾多一个运算符）与非法 token 同属语法错误
    ("incomplete input", ErrorType.SQL_SYNTAX_ERROR),
    ("unrecognized token", ErrorType.SQL_SYNTAX_ERROR),
    ("no such table", ErrorType.TABLE_NOT_FOUND),
    ("no such column", ErrorType.COLUMN_NOT_FOUND),
    ("interrupted", ErrorType.SQL_TIMEOUT_ERROR),
    ("database is locked", ErrorType.SQL_TIMEOUT_ERROR),
    ("attempt to write a readonly database", ErrorType.SQL_PERMISSION_ERROR),
    ("not authorized", ErrorType.SQL_PERMISSION_ERROR),
)


def is_sqlite_error(exc: BaseException) -> bool:
    """判断是否为 SQLite 异常。"""
    return isinstance(exc, sqlite3.Error)


def _classify_sqlite_error(error: sqlite3.Error, stage: ExecutionStage) -> ToolError:
    message = str(error)
    lowered = message.lower()
    for needle, error_type in _SQLITE_MESSAGE_RULES:
        if needle in lowered:
            if error_type is ErrorType.SQL_TIMEOUT_ERROR and lowered.strip() == "interrupted":
                message = "SQL 执行超时，已中止"
            return ToolError(error_type, message, stage)

    default_type = (
        ErrorType.DATABASE_CONNECTION_ERROR
        if stage is ExecutionStage.DATABASE_CONNECT
        else ErrorType.SQL_EXECUTION_ERROR
    )
    return ToolError(default_type, message, stage)


def classify_exception(exc: BaseException, stage: ExecutionStage) -> ToolError:
    """把任意异常转换为统一错误对象。

    判定优先使用异常类（本项目的分层异常），其次根据 SQLite 报错文本细分，
    最后按执行阶段回退到合理的默认类型。
    """
    if isinstance(exc, SQLNotAllowedError):
        return ToolError(ErrorType.SQL_PERMISSION_ERROR, str(exc), stage)
    if isinstance(exc, QueryTimeoutError):
        return ToolError(ErrorType.SQL_TIMEOUT_ERROR, str(exc), stage)
    if isinstance(exc, DatabaseNotFoundError):
        return ToolError(ErrorType.DATABASE_NOT_FOUND, str(exc), stage)
    if isinstance(exc, DatabaseConnectionError):
        return ToolError(ErrorType.DATABASE_CONNECTION_ERROR, str(exc), stage)
    if isinstance(exc, ConfigError):
        # 配置缺失/非法属于项目自身问题，不是模型可修正的 SQL 错误
        return ToolError(ErrorType.INTERNAL_ERROR, str(exc), stage)
    if isinstance(exc, sqlite3.Error):
        return _classify_sqlite_error(exc, stage)
    if isinstance(exc, ValueError):
        if stage is ExecutionStage.DATABASE_LOCATE:
            return ToolError(ErrorType.DATABASE_NOT_FOUND, str(exc), stage)
        if stage is ExecutionStage.SQL_SAFETY_CHECK:
            return ToolError(ErrorType.SQL_SYNTAX_ERROR, str(exc), stage)
        return ToolError(ErrorType.INTERNAL_ERROR, str(exc), stage)

    message = str(exc) or type(exc).__name__
    return ToolError(ErrorType.INTERNAL_ERROR, message, stage)
