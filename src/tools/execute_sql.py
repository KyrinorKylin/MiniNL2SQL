"""SQL 执行工具。

接收 ``db_id`` 与 SQL，在只读连接上执行查询，同时产出两份结果：

- ``observation``：给 Agent 看的展示结果，行数受 ``max_rows`` 限制，避免大量数据撑爆上下文；
- ``full_result``：截断前的完整结果，供评估模块计算执行准确率，不做任何截断。

设计约束：
- 只读连接（``mode=ro``）+ 语句白名单，双重保证只有查询能执行；
- 单条 SQL 受 ``configs/common.yaml`` 中的 ``database.query_timeout`` 限制；
- 展示行数受 ``configs/common.yaml`` 中的 ``sql_tool.max_rows`` 限制；
- 任何异常都转成结构化错误，不向调用方抛异常；
- 查询成功但无数据时返回 ``success: true`` 与空 ``rows``，并在 ``notice`` 中说明空结果不是错误；
- ``shape`` 始终是真实的 ``[行数, 列数]``，与是否截断无关。

输出格式::

    {
        "full_result": {
            "shape": [5000, 2],                # [行数, 列数]
            "columns": ["aid", "name"],
            "rows": [[1, "alice"], ...],       # 全部行
        },
        "observation": {
            "success": true,
            "shape": [5000, 2],                # 真实 [行数, 列数]
            "columns": ["aid", "name"],
            "rows": [[1, "alice"], ...],       # 最多 max_rows 行
            "error": null,
            "truncated": true,
            "max_rows": 25,
            "notice": "结果超过限制，仅展示前 25 行，真实行数为 5000 行",
        },
    }

执行失败时 ``full_result`` 为 ``None``，``observation.success`` 为 ``false``，
``error`` 中给出异常类型与可读信息。
"""

from __future__ import annotations

import sqlite3

from src.database.connection import database_connection
from src.utils.config import ConfigError, DatabaseConfig, load_sql_tool_config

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


def _failure(error_type: str, message: str, max_rows: int) -> dict:
    """构造失败结果：没有可评估的数据，``full_result`` 为 None。"""
    return {
        "full_result": None,
        "observation": {
            "success": False,
            "shape": [0, 0],
            "columns": [],
            "rows": [],
            "error": {"type": error_type, "message": message},
            "truncated": False,
            "max_rows": max_rows,
            "notice": None,
        },
    }


def _success(columns: list[str], rows: list[list], max_rows: int) -> dict:
    """构造成功结果：观察视图截断到 max_rows，完整视图保留全部行。"""
    shape = [len(rows), len(columns)]
    truncated = len(rows) > max_rows
    if not rows:
        # 空结果不等于执行失败，显式告知模型这是"查询成功但无数据"
        notice = "查询执行成功，但没有满足条件的数据；空结果不代表执行错误"
    elif truncated:
        notice = f"结果超过限制，仅展示前 {max_rows} 行，真实行数为 {len(rows)} 行"
    else:
        notice = f"结果未超过限制，共 {len(rows)} 行"

    return {
        "full_result": {
            "shape": list(shape),
            "columns": columns,
            "rows": rows,
        },
        "observation": {
            "success": True,
            "shape": list(shape),
            "columns": columns,
            "rows": rows[:max_rows],
            "error": None,
            "truncated": truncated,
            "max_rows": max_rows,
            "notice": notice,
        },
    }


def execute_sql(
    db_id: str,
    sql: str,
    *,
    max_rows: int | None = None,
    config: DatabaseConfig | None = None,
) -> dict:
    """在指定数据库上执行一条只读查询。

    Args:
        db_id: 数据库标识，例如 ``"academic"``。
        sql: 待执行的 SQL，只允许 SELECT / WITH / VALUES / EXPLAIN 查询。
        max_rows: ``observation.rows`` 最多返回的行数，默认取 ``sql_tool.max_rows``
            （``configs/common.yaml``）；``full_result`` 不受影响。
        config: 自定义数据库配置，默认读取 ``configs/common.yaml``。

    Returns:
        ``{"full_result": ..., "observation": ...}`` 结构化结果；执行失败时
        ``full_result`` 为 None，``observation`` 中给出异常类型与可读信息（不含堆栈）。
    """
    if max_rows is None:
        try:
            max_rows = load_sql_tool_config().max_rows
        except ConfigError as exc:
            return _failure("ConfigError", str(exc), 0)
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 1:
        return _failure("ValueError", f"max_rows 必须是正整数，收到: {max_rows!r}", 0)
    if not isinstance(db_id, str) or not db_id.strip():
        return _failure("ValueError", f"db_id 必须是非空字符串，收到: {db_id!r}", max_rows)
    if not isinstance(sql, str) or not sql.strip():
        return _failure("ValueError", "sql 必须是非空字符串", max_rows)

    keyword = _leading_keyword(sql)
    if keyword is None:
        return _failure("NotAllowedSQL", "SQL 为空或仅包含注释", max_rows)
    if keyword not in _ALLOWED_KEYWORDS:
        if keyword in _WRITE_KEYWORDS:
            message = f"拒绝写操作：SQL 工具只允许查询（检测到 {keyword.upper()}）"
        else:
            message = (
                "仅支持 SELECT / WITH / VALUES / EXPLAIN 查询"
                f"（检测到关键字 {keyword.upper()}）"
            )
        return _failure("NotAllowedSQL", message, max_rows)

    try:
        with database_connection(db_id.strip(), config=config) as connection:
            cursor = connection.cursor()
            cursor.execute(sql)
            columns = [description[0] for description in cursor.description or ()]
            rows = [list(row) for row in cursor.fetchall()]
    except sqlite3.OperationalError as exc:
        # 执行超时在连接层表现为中断信号；工具层转成可读的超时错误
        if "interrupted" in str(exc).lower():
            return _failure("QueryTimeoutError", "SQL 执行超时，已中止", max_rows)
        return _failure(type(exc).__name__, str(exc), max_rows)
    except Exception as exc:  # noqa: BLE001 工具层必须把任何异常转成 Observation
        return _failure(type(exc).__name__, str(exc), max_rows)

    return _success(columns, rows, max_rows)
