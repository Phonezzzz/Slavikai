from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from config.private_json import write_private_json
from config.state_paths import (
    LEGACY_TOOLS_CONFIG_PATH,
    TOOLS_CONFIG_PATH,
    migrate_legacy_state_file,
)
from llm.strict_json import loads_strict, read_bounded_text_file

DEFAULT_TOOLS_STATE: dict[str, bool] = {
    "fs": True,
    "shell": False,
    "web": False,
    "project": True,
    "img": False,
    "tts": False,
    "stt": False,
    "safe_mode": True,
}


@dataclass
class ToolsConfig:
    fs: bool = DEFAULT_TOOLS_STATE["fs"]
    shell: bool = DEFAULT_TOOLS_STATE["shell"]
    web: bool = DEFAULT_TOOLS_STATE["web"]
    project: bool = DEFAULT_TOOLS_STATE["project"]
    img: bool = DEFAULT_TOOLS_STATE["img"]
    tts: bool = DEFAULT_TOOLS_STATE["tts"]
    stt: bool = DEFAULT_TOOLS_STATE["stt"]
    safe_mode: bool = DEFAULT_TOOLS_STATE["safe_mode"]

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ToolsConfig:
        def _get_bool(key: str) -> bool:
            val = data.get(key, DEFAULT_TOOLS_STATE[key])
            if isinstance(val, bool):
                return val
            raise ValueError(f"Некорректное значение для {key}: {val}")

        return cls(
            fs=_get_bool("fs"),
            shell=_get_bool("shell"),
            web=_get_bool("web"),
            project=_get_bool("project"),
            img=_get_bool("img"),
            tts=_get_bool("tts"),
            stt=_get_bool("stt"),
            safe_mode=_get_bool("safe_mode"),
        )


# Persistent state (.run/): tool toggles (incl. safe_mode) are user
# state and must survive a deploy into a fresh code tree.
DEFAULT_PATH = TOOLS_CONFIG_PATH


def _migrate_if_default(path: Path) -> None:
    if path == DEFAULT_PATH:
        migrate_legacy_state_file(DEFAULT_PATH, LEGACY_TOOLS_CONFIG_PATH)


def load_tools_config(path: Path = DEFAULT_PATH) -> ToolsConfig:
    _migrate_if_default(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return ToolsConfig()
    try:
        # Strict: a duplicated safe_mode/shell key must not silently
        # disable safe mode or enable tools (last-wins).
        data = loads_strict(
            read_bounded_text_file(path, encoding="utf-8-sig"),
            duplicate_key_prefix="duplicate tools config key",
        )
        if not isinstance(data, dict):
            raise ValueError("tools.json должен содержать объект.")
        return ToolsConfig.from_dict(data)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Ошибка чтения конфигурации tools: {exc}") from exc


def save_tools_config(config: ToolsConfig, path: Path = DEFAULT_PATH) -> None:
    _migrate_if_default(path)
    write_private_json(path, config.to_dict())
