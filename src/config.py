"""Quản lý đường dẫn dự án và đọc cấu hình từ configs/experiment_config.yaml."""

from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.yaml"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Đọc tệp cấu hình thực nghiệm YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
