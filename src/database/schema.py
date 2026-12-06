"""Schema 获取工具。

读取 SQLite 库的表结构（表名、字段、类型、主键、外键及关联关系），
并渲染成模型易读的结构化文本。

典型用法::

    from src.database.schema import get_schema, get_schema_text

    text = get_schema_text("academic")                 # 全部表
    text = get_schema_text("academic", "domain_author")  # 单表
    schema = get_schema("academic")                    # 结构化对象

输出示例::

    Database: academic (2 tables)

    Table: author
      Columns:
        - aid: INT, primary key
        - homepage: TEXT
        - name: TEXT
        - oid: INT
      Primary Key: aid
      Foreign Keys:
        - (oid) -> organization(oid)
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from src.database.connection import database_connection


@dataclass(frozen=True)
class ColumnInfo:
    """一个字段的元信息。"""

    name: str
    type: str
    primary_key: bool = False


@dataclass(frozen=True)
class ForeignKeyInfo:
    """一条外键关联，支持复合外键（多字段指向同一张表）。"""

    columns: tuple[str, ...]
    referenced_table: str
    referenced_columns: tuple[str, ...]


@dataclass(frozen=True)
class TableInfo:
    """一张表的完整结构。"""

    name: str
    columns: tuple[ColumnInfo, ...]
    foreign_keys: tuple[ForeignKeyInfo, ...] = ()

    @property
    def primary_key_columns(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns if column.primary_key)


@dataclass(frozen=True)
class DatabaseSchema:
    """一个数据库的结构。"""

    db_id: str
    tables: tuple[TableInfo, ...]


def _quote_identifier(name: str) -> str:
    """按 SQLite 规则引用标识符，避免保留字或特殊字符破坏 PRAGMA 语句。"""
    return '"' + name.replace('"', '""') + '"'


def _list_tables(connection: sqlite3.Connection) -> list[str]:
    return [
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
    ]


def _primary_key_columns(connection: sqlite3.Connection, table_name: str) -> tuple[str, ...]:
    rows = connection.execute(f"PRAGMA table_info({_quote_identifier(table_name)})").fetchall()
    # 第 6 列 pk 为 0 表示非主键，大于 0 表示主键中的位置
    return tuple(row[1] for row in sorted(rows, key=lambda row: row[5]) if row[5] > 0)


def _read_columns(connection: sqlite3.Connection, table_name: str) -> tuple[ColumnInfo, ...]:
    columns = []
    for _, name, column_type, _, _, pk_position in connection.execute(
        f"PRAGMA table_info({_quote_identifier(table_name)})"
    ):
        columns.append(
            ColumnInfo(
                name=name,
                type=(column_type or "UNKNOWN").strip().upper() or "UNKNOWN",
                primary_key=pk_position > 0,
            )
        )
    return tuple(columns)


def _read_foreign_keys(
    connection: sqlite3.Connection, table_name: str
) -> tuple[ForeignKeyInfo, ...]:
    rows = connection.execute(
        f"PRAGMA foreign_key_list({_quote_identifier(table_name)})"
    ).fetchall()
    # 同一 id 的多行属于同一条复合外键，按 seq 顺序拼接字段
    grouped: dict[int, dict] = {}
    for fk_id, seq, referenced_table, from_column, to_column, *_ in rows:
        group = grouped.setdefault(fk_id, {"table": referenced_table, "from": [], "to": []})
        group["from"].append((seq, from_column))
        group["to"].append((seq, to_column))

    foreign_keys = []
    for fk_id in sorted(grouped):
        group = grouped[fk_id]
        referenced_table = group["table"]
        referenced_columns = [column for _, column in sorted(group["to"])]
        # 省略被引用字段时（REFERENCES t），SQLite 返回 None，回退到该表主键
        if any(column is None for column in referenced_columns):
            primary_keys = _primary_key_columns(connection, referenced_table)
            referenced_columns = [
                column
                if column is not None
                else (primary_keys[index] if index < len(primary_keys) else "?")
                for index, column in enumerate(referenced_columns)
            ]
        foreign_keys.append(
            ForeignKeyInfo(
                columns=tuple(column for _, column in sorted(group["from"])),
                referenced_table=referenced_table,
                referenced_columns=tuple(referenced_columns),
            )
        )
    return tuple(foreign_keys)


def _read_table(connection: sqlite3.Connection, table_name: str) -> TableInfo:
    return TableInfo(
        name=table_name,
        columns=_read_columns(connection, table_name),
        foreign_keys=_read_foreign_keys(connection, table_name),
    )


def _match_table(table_names: list[str], table_name: str) -> str:
    """在真实表名中定位用户输入的表名，大小写不敏感。"""
    if table_name in table_names:
        return table_name
    lowered = {name.lower(): name for name in table_names}
    matched = lowered.get(table_name.lower())
    if matched is None:
        raise ValueError(f"表不存在: {table_name!r}")
    return matched


def get_schema(db_id: str, table_name: str | None = None) -> DatabaseSchema:
    """读取指定数据库（或其中一张表）的结构。

    Args:
        db_id: 数据库标识，例如 ``"academic"``。
        table_name: 可选，只读取该表；不传则读取全部表。

    Returns:
        结构化 Schema 对象。

    Raises:
        DatabaseNotFoundError: db_id 对应的库不存在。
        ValueError: 指定的表不存在。
    """
    if table_name is not None and (not isinstance(table_name, str) or not table_name.strip()):
        raise ValueError(f"table_name 必须是非空字符串，收到: {table_name!r}")

    with database_connection(db_id) as connection:
        table_names = _list_tables(connection)
        if table_name is not None:
            table_names = [_match_table(table_names, table_name.strip())]
        tables = tuple(_read_table(connection, name) for name in table_names)

    return DatabaseSchema(db_id=db_id, tables=tables)


def format_schema(schema: DatabaseSchema) -> str:
    """把结构化的 Schema 渲染为模型易读的文本。"""
    lines = [f"Database: {schema.db_id} ({len(schema.tables)} tables)", ""]
    if not schema.tables:
        return "\n".join(lines + ["(no tables)"]).rstrip() + "\n"

    for table in schema.tables:
        lines.append(f"Table: {table.name}")
        lines.append("  Columns:")
        for column in table.columns:
            marker = ", primary key" if column.primary_key else ""
            lines.append(f"    - {column.name}: {column.type}{marker}")

        if table.primary_key_columns:
            lines.append(f"  Primary Key: {', '.join(table.primary_key_columns)}")

        if table.foreign_keys:
            lines.append("  Foreign Keys:")
            for foreign_key in table.foreign_keys:
                source = ", ".join(foreign_key.columns)
                target = ", ".join(foreign_key.referenced_columns)
                lines.append(
                    f"    - ({source}) -> {foreign_key.referenced_table}({target})"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def get_schema_text(db_id: str, table_name: str | None = None) -> str:
    """读取 Schema 并直接返回结构化文本，是 Agent 工具的默认入口。"""
    return format_schema(get_schema(db_id, table_name=table_name))
