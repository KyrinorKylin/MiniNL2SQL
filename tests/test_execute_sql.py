"""SQL 执行工具正常路径测试（阶段 1 第三部分）。

目标：验证 ``src/tools/execute_sql.py`` 能否正确执行查询，并返回 Agent 可消费的结果。

测试策略（混合）：

- **精确断言**：用 ``tests/conftest.py`` 的临时样例库，行值、列名、``shape``、
  截断规则都可预期，保证离线、确定性；
- **真实数据冒烟**：用 ``data/raw/database`` 下的 Spider 库与 ``dev_gold.sql``
  中的真实查询，验证真实 Schema 与数据规模下工具仍可用。``data/`` 被 git 忽略，
  数据缺失时自动 ``skip``，不会让测试失败。

正常路径只覆盖“能查、查得对、结果可消费”；错误分类与安全拦截由后续部分单独覆盖。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tools.execute_sql import execute_sql
from src.utils.config import (
    ConfigError,
    DatabaseConfig,
    load_database_config,
    load_sql_tool_config,
)


def _sequence_sql(row_count: int) -> str:
    """生成恰好 ``row_count`` 行的只读递归 CTE 查询。"""
    return (
        "WITH RECURSIVE seq(x) AS ("
        "SELECT 1 UNION ALL SELECT x + 1 FROM seq"
        f" WHERE x < {row_count}"
        ") SELECT x FROM seq"
    )


@pytest.fixture(scope="module")
def spider_config() -> DatabaseConfig:
    """默认配置下的 Spider 数据库配置；数据缺失时跳过真实数据测试。"""
    try:
        config = load_database_config()
    except ConfigError as exc:  # pragma: no cover - 仅在配置缺失时触发
        pytest.skip(f"默认数据库配置不可用: {exc}")
    if not config.database_dir.is_dir():  # pragma: no cover - 仅在未下载数据时触发
        pytest.skip("未找到 data/raw/database，跳过真实数据测试")
    return config


def _require_spider_db(config: DatabaseConfig, db_id: str) -> None:
    path = Path(config.path_template.format(dir=config.database_dir, db_id=db_id))
    if not path.is_file():  # pragma: no cover - 仅在该库缺失时触发
        pytest.skip(f"未找到 {db_id} 数据库，跳过真实数据测试")


class TestBasicExecution:
    """基础查询：列、行、shape 与两份结果的一致性。"""

    def test_select_returns_agent_consumable_result(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop",
            "SELECT id, name FROM customers ORDER BY id",
            config=db_config,
        )

        observation = result["observation"]
        assert observation["success"] is True
        assert observation["error"] is None
        assert observation["columns"] == ["id", "name"]
        assert observation["rows"] == [[1, "Ann"], [2, "Bob"], [3, "Cy"]]
        assert observation["shape"] == [3, 2]
        assert observation["truncated"] is False
        assert observation["max_rows"] == load_sql_tool_config().max_rows
        assert "查询成功" in observation["notice"]

        # 未截断时，评估用完整结果应与 Agent 展示结果一致
        assert result["full_result"] == {
            "shape": [3, 2],
            "columns": ["id", "name"],
            "rows": [[1, "Ann"], [2, "Bob"], [3, "Cy"]],
        }

    def test_shape_is_rows_then_columns(self, db_config: DatabaseConfig):
        tall = execute_sql(
            "shop", "SELECT id FROM customers ORDER BY id", config=db_config
        )
        wide = execute_sql(
            "shop", "SELECT 1 AS a, 2 AS b, 3 AS c", config=db_config
        )

        # 3 行 1 列 vs 1 行 3 列，可以直接区分 shape 两个分量的顺序
        assert tall["observation"]["shape"] == [3, 1]
        assert wide["observation"]["shape"] == [1, 3]

    def test_aggregate_query(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop", "SELECT COUNT(*) AS total FROM customers", config=db_config
        )

        assert result["observation"]["columns"] == ["total"]
        assert result["observation"]["rows"] == [[3]]
        assert result["observation"]["shape"] == [1, 1]

    def test_value_types_are_preserved(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop",
            "SELECT 1 AS i, 1.5 AS f, 'x' AS s, NULL AS n",
            config=db_config,
        )

        assert result["observation"]["rows"] == [[1, 1.5, "x", None]]

    def test_rows_are_lists_and_columns_are_strings(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop", "SELECT id, name FROM customers ORDER BY id", config=db_config
        )

        observation = result["observation"]
        assert all(isinstance(column, str) for column in observation["columns"])
        assert all(isinstance(row, list) for row in observation["rows"])
        assert all(isinstance(row, list) for row in result["full_result"]["rows"])

    def test_empty_result_is_success_not_error(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop",
            "SELECT id, name, city FROM customers WHERE id = 999",
            config=db_config,
        )

        observation = result["observation"]
        assert observation["success"] is True
        assert observation["error"] is None
        assert observation["rows"] == []
        assert observation["columns"] == ["id", "name", "city"]
        assert observation["shape"] == [0, 3]
        assert observation["truncated"] is False
        assert "空结果" in observation["notice"]
        assert result["full_result"] == {
            "shape": [0, 3],
            "columns": ["id", "name", "city"],
            "rows": [],
        }

    def test_result_is_json_serializable(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop",
            "SELECT id, name, city FROM customers ORDER BY id",
            config=db_config,
        )

        # Agent 轨迹通常要序列化保存，返回结构必须能直接 json.dumps
        assert json.loads(json.dumps(result, ensure_ascii=False)) == result

    def test_repeated_executions_are_independent(self, db_config: DatabaseConfig):
        first = execute_sql("shop", "SELECT COUNT(*) FROM customers", config=db_config)
        second = execute_sql("shop", "SELECT COUNT(*) FROM products", config=db_config)

        assert first["observation"]["rows"] == [[3]]
        assert second["observation"]["rows"] == [[2]]


class TestAllowedQueryForms:
    """白名单内允许的查询写法。"""

    def test_cte_query(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop",
            "WITH doubled AS ("
            "SELECT id, id * 2 AS twice FROM customers"
            ") SELECT id, twice FROM doubled ORDER BY id",
            config=db_config,
        )

        observation = result["observation"]
        assert observation["success"] is True
        assert observation["columns"] == ["id", "twice"]
        assert observation["rows"] == [[1, 2], [2, 4], [3, 6]]

    def test_values_query(self, db_config: DatabaseConfig):
        result = execute_sql("shop", "VALUES (1), (2)", config=db_config)

        observation = result["observation"]
        assert observation["success"] is True
        assert observation["columns"] == ["column1"]
        assert observation["rows"] == [[1], [2]]

    def test_explain_query(self, db_config: DatabaseConfig):
        result = execute_sql("shop", "EXPLAIN SELECT 1", config=db_config)

        observation = result["observation"]
        assert observation["success"] is True
        assert observation["shape"][0] > 0
        assert observation["shape"][1] > 0

    def test_leading_comments_and_whitespace(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop",
            "-- 行注释\n/* 块注释 */\n   SELECT 1 AS v",
            config=db_config,
        )

        assert result["observation"]["success"] is True
        assert result["observation"]["rows"] == [[1]]


class TestRowLimiting:
    """展示行截断与完整结果保留。"""

    def test_default_max_rows_is_applied(self, db_config: DatabaseConfig):
        default_limit = load_sql_tool_config().max_rows
        total_rows = default_limit + 5

        result = execute_sql("shop", _sequence_sql(total_rows), config=db_config)

        observation = result["observation"]
        assert observation["success"] is True
        assert observation["max_rows"] == default_limit
        assert observation["shape"] == [total_rows, 1]
        assert len(observation["rows"]) == default_limit
        assert observation["truncated"] is True
        assert len(result["full_result"]["rows"]) == total_rows
        assert str(total_rows) in observation["notice"]
        assert str(default_limit) in observation["notice"]

    def test_explicit_max_rows(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop", _sequence_sql(30), max_rows=10, config=db_config
        )

        observation = result["observation"]
        assert observation["max_rows"] == 10
        assert observation["shape"] == [30, 1]
        assert len(observation["rows"]) == 10
        assert observation["truncated"] is True
        assert result["full_result"]["rows"] == [[value] for value in range(1, 31)]

    def test_row_count_equal_to_limit_is_not_truncated(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop", _sequence_sql(30), max_rows=30, config=db_config
        )

        observation = result["observation"]
        assert observation["truncated"] is False
        assert len(observation["rows"]) == 30
        assert observation["rows"] == result["full_result"]["rows"]
        assert "未超过限制" in observation["notice"]

    def test_small_result_is_not_truncated(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop", "SELECT id FROM customers ORDER BY id", max_rows=3, config=db_config
        )

        observation = result["observation"]
        assert observation["truncated"] is False
        assert observation["rows"] == result["full_result"]["rows"] == [[1], [2], [3]]

    def test_full_result_is_always_complete(self, db_config: DatabaseConfig):
        result = execute_sql(
            "shop", "SELECT id FROM customers ORDER BY id", max_rows=1, config=db_config
        )

        assert len(result["observation"]["rows"]) == 1
        assert result["observation"]["truncated"] is True
        assert result["full_result"]["rows"] == [[1], [2], [3]]
        assert result["full_result"]["shape"] == [3, 1]


class TestMaxRowsValidation:
    """max_rows 参数的正常边界校验。"""

    @pytest.mark.parametrize("bad_max_rows", [0, -1, True, 1.5, "10"])
    def test_invalid_max_rows_returns_failure(
        self, db_config: DatabaseConfig, bad_max_rows
    ):
        result = execute_sql(
            "shop", "SELECT 1", max_rows=bad_max_rows, config=db_config
        )

        observation = result["observation"]
        assert result["full_result"] is None
        assert observation["success"] is False
        assert observation["shape"] == [0, 0]
        assert observation["rows"] == []
        assert observation["error"]["type"] == "InternalError"


class TestRealSpiderData:
    """真实 Spider 数据冒烟：真实 Schema、真实查询、真实规模。"""

    # 直接取自 data/raw/dev_gold.sql 的真实查询
    GOLD_CASES = [
        ("concert_singer", "SELECT count(*) FROM singer"),
        (
            "concert_singer",
            "SELECT name ,  country ,  age FROM singer ORDER BY age DESC",
        ),
        (
            "concert_singer",
            "SELECT DISTINCT country FROM singer WHERE age  >  20",
        ),
        ("academic", "SELECT count(*) FROM author"),
    ]

    @pytest.mark.parametrize(("db_id", "sql"), GOLD_CASES)
    def test_real_gold_query_executes_with_consistent_shape(
        self, spider_config: DatabaseConfig, db_id: str, sql: str
    ):
        _require_spider_db(spider_config, db_id)

        result = execute_sql(db_id, sql, config=spider_config)
        observation = result["observation"]

        assert observation["success"] is True
        assert observation["error"] is None
        assert observation["columns"]
        assert observation["shape"] == [
            len(result["full_result"]["rows"]),
            len(observation["columns"]),
        ]
        assert len(result["full_result"]["rows"]) >= 1
        # 展示行数等于完整行数与上限的较小值
        assert len(observation["rows"]) == min(
            observation["shape"][0], observation["max_rows"]
        )
        json.dumps(result)

    def test_real_count_query_is_positive(self, spider_config: DatabaseConfig):
        _require_spider_db(spider_config, "concert_singer")

        result = execute_sql(
            "concert_singer", "SELECT count(*) FROM singer", config=spider_config
        )

        assert result["observation"]["success"] is True
        assert result["observation"]["shape"] == [1, 1]
        assert result["observation"]["rows"][0][0] > 0

    def test_real_table_truncation(self, spider_config: DatabaseConfig):
        _require_spider_db(spider_config, "concert_singer")

        result = execute_sql(
            "concert_singer", "SELECT * FROM singer", max_rows=1, config=spider_config
        )
        observation = result["observation"]

        assert observation["success"] is True
        assert observation["truncated"] is True
        assert len(observation["rows"]) == 1
        assert observation["shape"][0] > 1
        assert observation["rows"] == result["full_result"]["rows"][:1]
        assert len(result["full_result"]["rows"]) == observation["shape"][0]
