"""配置文件加载：读取 YAML、深度合并，供 GPU 参数/负载形状/规则参数使用。"""

from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_yaml(path: Path) -> Dict[str, Any]:
    """读取单个 YAML 文件并返回字典；文件不存在时抛出 FileNotFoundError。"""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """将 override 深度合并进 base（返回新字典，不修改入参）。

    配置优先级约定：实测/显式传入 > 规则配置文件 > 默认值。
    """
    result = dict(base)
    if not override:
        return result
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result
