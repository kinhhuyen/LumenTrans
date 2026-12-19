from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

from models import AppConfig


def get_app_data_dir() -> Path:
    """Return writable app directory: next to LumenTrans.exe when frozen, or project dir in dev."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


DEFAULT_CONFIG_PATH = get_app_data_dir() / "config.json"


class ConfigManager:
    """Thread-safe JSON config loader/saver with environment-variable API key fallback."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.config_path = Path(config_path) if config_path is not None else (get_app_data_dir() / "config.json")

    def load(self) -> AppConfig:
        raw_data: dict | None = None
        existed = self.config_path.exists()
        if existed:
            try:
                text = self.config_path.read_text(encoding="utf-8")
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    raw_data = parsed
            except (OSError, json.JSONDecodeError):
                raw_data = None

        config = AppConfig.from_dict(raw_data)

        # On first run (no config.json), persist a clean default config with empty API keys FIRST
        # so any environment-variable key is never accidentally written to disk.
        if not existed:
            try:
                clean_default = AppConfig.from_dict(config.to_dict())
                clean_default.api_key = ""
                self.save(clean_default)
            except OSError:
                pass

        # Auto-fill API key in memory from environment if not saved in config.json
        if not config.api_key:
            if config.provider == "gemini":
                env_key = os.environ.get("GEMINI_API_KEY", "").strip()
                if env_key:
                    config.api_key = env_key
            elif config.provider == "openai_compat":
                env_key = os.environ.get("OPENAI_API_KEY", "").strip()
                if env_key:
                    config.api_key = env_key

        return config

    def save(self, config: AppConfig) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(config.to_dict(), ensure_ascii=False, indent=2)

        fd, tmp_name = tempfile.mkstemp(
            prefix=".config_",
            suffix=".tmp",
            dir=str(self.config_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, self.config_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


def load_config(config_path: str | Path | None = None) -> AppConfig:
    return ConfigManager(config_path).load()


def save_config(config: AppConfig, config_path: str | Path | None = None) -> None:
    ConfigManager(config_path).save(config)
