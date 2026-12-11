
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "pu13_panel.json"


def load_panel_config(config_path: Optional[str] = None) -> Dict:
    """Читает JSON-конфигурацию пульта из файла."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Файл конфигурации пульта не найден: {path}. "
            f"Убедитесь, что существует configs/pu13_panel.json или укажите --config."
        )
    return json.loads(path.read_text(encoding="utf-8"))
