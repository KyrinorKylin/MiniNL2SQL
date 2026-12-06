"""SQL 执行工具。

接收 ``db_id`` 与 SQL，在只读连接上执行查询，返回结构化结果或结构化错误，
供 Agent 直接作为 Observation 使用。

设计约束：
- 只读连接（``mode=ro``）+ 语句白名单，双重保证只有查询能执行；
- 单条 SQL 受 ``configs/database.yaml`` 中的 ``query_timeout`` 限制；
- 任何异常都转成 ``{"success": false, "error": {...}}``，不向调用方抛异常；
- 查询成功但无数据时返回 ``success: true`` 与空 ``rows``。

输出格式::

    {
        "success": true,
        "shape": [2, 1],          # [列数, 行数]
        "columns": ["aid", "name"],
        "rows": [[1, "alice"]],
        "error": null,
    }

    {
        "success": false,
        "shape": [0, 0],
        "columns": [],
        "rows": [],
        "error": {"type": "OperationalError", "message": "no such table: student"},
    }
"""

from __future__ import annotations

import sqlite3

from src.database.connection import DatabaseConfig, database_connection

# 允许的查询语句首个关键字（WITH 用于 CTE 查询，VALUES 返回常量行，EXPLAIN 仅做执行计划分析）
_ALLOWED_KEYWORDS = {"select", "with", "values", "explain"}
# 明确属于写操作或其他非查询语句的关键字，用于给出更准确的拒绝原因
_WRITE_KEYWORDS = {
    "insert", "update", "delete", "replace",
    "drop", "alter", "create", "attach", "detach", "pragma",
    "vacuum", "reindex", "analyze",
    "begin", "commit", "rollback", "savepoint", "release", "end",
}


class NotAllowedSQL(ValueError):
    """SQL 不是查询语句，被工具拒绝。"""


def _leading_keyword(sql: str) -> str | None:
    """跳过空白与注释，返回 SQL 的首个关键字（小写）；无有效内容时返回 None。"""
    index, length = 0, len(sql)
    while index < length:
        char = sql[index]
        if char.isspace():
            index += 1
        elif sql.startswith("--", index):
            newline = sql.find("\n", index)
            if newline == -1:
                return None
            index = newline + 1
        elif sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            if end == -1:
                return None
            index = end + 2
        else:
            start = index
            while index < length and (sql[index].isalpha() or sql[index] == "_"):
                index += 1
            return sql[start:index].lower() or None
    return None


def _failure(error_type: str, message: str) -> dict:
    return {
        "success": False,
        "shape": [0, 0],
        "columns": [],
        "rows": [],
        "error": {"type": error_type, "message": message},
    }


def execute_sql(
    db_id: str,
    sql: str,
    *,
    config: DatabaseConfig | None = None,
) -> dict:
    """在指定数据库上执行一条只读查询。

    Args:
        db_id: 数据库标识，例如 ``"academic"``。
        sql: 待执行的 SQL，只允许 SELECT / WITH / VALUES / EXPLAIN。
        config: 自定义配置，默认读取 ``configs/database.yaml``。

    Returns:
        结构化结果字典；执行失败时 ``success`` 为 False，并在 ``error`` 中给出
        异常类型与可读信息（不含堆栈）。
    """
    if not isinstance(db_id, str) or not db_id.strip():
        return _failure("ValueError", f"db_id 必须是非空字符串，收到: {db_id!r}")
    if not isinstance(sql, str) or not sql.strip():
        return _failure("ValueError", "sql 必须是非空字符串")

    keyword = _leading_keyword(sql)
    if keyword is None:
        return _failure("NotAllowedSQL", "SQL 为空或仅包含注释")
    if keyword not in _ALLOWED_KEYWORDS:
        if keyword in _WRITE_KEYWORDS:
            message = f"拒绝写操作：SQL 工具只允许查询（检测到 {keyword.upper()}）"
        else:
            message = (
                "仅支持 SELECT / WITH / VALUES / EXPLAIN 查询"
                f"（检测到关键字 {keyword.upper()}）"
            )
        return _failure("NotAllowedSQL", message)

    try:
        with database_connection(db_id.strip(), config=config) as connection:
            cursor = connection.cursor()
            cursor.execute(sql)
            columns = [description[0] for description in cursor.description or ()]
            rows = [list(row) for row in cursor.fetchall()]
    except sqlite3.OperationalError as exc:
        # 执行超时在连接层表现为中断信号；工具层转成可读的超时错误
        if "interrupted" in str(exc).lower():
            return _failure("QueryTimeoutError", "SQL 执行超时，已中止")
        return _failure(type(exc).__name__, str(exc))
    except Exception as exc:  # noqa: BLE001 工具层必须把任何异常转成 Observation
        return _failure(type(exc).__name__, str(exc))

    return {
        "success": True,
        "shape": [len(columns), len(rows)],
        "columns": columns,
        "rows": rows,
        "error": None,
    }
