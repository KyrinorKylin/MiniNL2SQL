"""项目公共配置加载。

统一从 ``configs/common.yaml`` 读取配置，目前包含两个配置段：

- ``database``：数据库目录、路径模板与执行超时；
- ``sql_tool``：SQL 执行工具展示给 Agent 的最大行数。

同一进程内按配置文件路径缓存解析结果。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

# 项目根目录：src/utils/config.py -> src/utils -> src -> 项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 公共配置文件
COMMON_CONFIG_PATH = PROJECT_ROOT / "configs" / "common.yaml"


class ConfigError(ValueError):
    """配置文件缺失、格式错误或取值非法。"""


class DatabaseConfigError(ConfigError):
    """``database`` 段配置非法。"""


@dataclass(frozen=True)
class DatabaseConfig:
    """数据库访问配置，来源于 ``common.yaml`` 的 ``database`` 段。"""

    database_dir: Path
    path_template: str
    query_timeout: float


@dataclass(frozen=True)
class SQLToolConfig:
    """SQL 执行工具配置，来源于 ``common.yaml`` 的 ``sql_tool`` 段。"""

    max_rows: int


@lru_cache(maxsize=8)
def _load_yaml(config_path: Path) -> dict:
    if not config_path.is_file():
        raise ConfigError(f"配置文件不存在: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as file:
            raw = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件解析失败: {config_path}（{exc}）") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"配置文件内容必须是 YAML 映射: {config_path}")
    return raw


def _read_section(config_path: str | Path, section_name: str) -> dict:
    raw = _load_yaml(Path(config_path).resolve())
    section = raw.get(section_name)
    if not isinstance(section, dict):
        raise ConfigError(f"配置缺少顶层 `{section_name}` 段: {config_path}")
    return section


def load_database_config(
    config_path: str | Path = COMMON_CONFIG_PATH,
) -> DatabaseConfig:
    """加载并校验 ``database`` 段配置。

    Raises:
        ConfigError: 文件缺失或不是合法 YAML。
        DatabaseConfigError: 字段缺失或取值非法。
    """
    section = _read_section(config_path, "database")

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
        path_template.format(dir=resolved_dir, db_id="__db_id__")
    except (KeyError, IndexError, ValueError) as exc:
        raise DatabaseConfigError(
            f"配置项 database.path_template 非法，仅支持 {{dir}} 与 {{db_id}} 占位符: {path_template!r}"
        ) from exc

    return DatabaseConfig(
        database_dir=resolved_dir,
        path_template=path_template,
        query_timeout=float(query_timeout),
    )


def load_sql_tool_config(
    config_path: str | Path = COMMON_CONFIG_PATH,
) -> SQLToolConfig:
    """加载并校验 ``sql_tool`` 段配置。

    Raises:
        ConfigError: 文件缺失、不是合法 YAML 或 max_rows 非法。
    """
    section = _read_section(config_path, "sql_tool")
    max_rows = section.get("max_rows")

    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 1:
        raise ConfigError("配置项 sql_tool.max_rows 必须是正整数")

    return SQLToolConfig(max_rows=max_rows)
