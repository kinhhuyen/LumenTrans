from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import sqlite3
import sys
import threading
import time

from models import SourceLang


def _default_cache_dir() -> Path:
    """Place translation_cache.db next to LumenTrans.exe when frozen, or project dir in dev."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


DEFAULT_CACHE_DB_PATH = _default_cache_dir() / "translation_cache.db"
DEFAULT_MAX_MEMORY_ITEMS = 2000


def normalize_cache_text(text: str) -> str:
    """Collapse surrounding and repeated whitespace for stable cache keys."""
    return " ".join(str(text or "").strip().split())


class CacheManager:
    """Two-tier translation cache: in-memory LRU OrderedDict + thread-safe SQLite store."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        max_memory_items: int = DEFAULT_MAX_MEMORY_ITEMS,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_CACHE_DB_PATH
        self.max_memory_items = max(1, int(max_memory_items))
        self._lock = threading.Lock()
        self._memory: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self) -> None:
        try:
            if str(self.db_path) != ":memory:":
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.Error:
                pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    source_lang TEXT NOT NULL,
                    style_preset TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (source_lang, style_preset, normalized_text)
                )
                """
            )
            conn.commit()
            self._conn = conn
        except (OSError, sqlite3.Error):
            self._conn = None

    @staticmethod
    def _make_key(
        source_lang: SourceLang,
        style_preset: str,
        text: str,
    ) -> tuple[str, str, str] | None:
        normalized = normalize_cache_text(text)
        if not normalized:
            return None
        lang = SourceLang.from_value(source_lang).value
        style = str(style_preset or "natural").strip() or "natural"
        return (lang, style, normalized)

    def _put_memory_locked(self, key: tuple[str, str, str], translated: str) -> None:
        self._memory[key] = translated
        self._memory.move_to_end(key)
        while len(self._memory) > self.max_memory_items:
            self._memory.popitem(last=False)

    def get(
        self,
        source_lang: SourceLang,
        style_preset: str,
        text: str,
    ) -> str | None:
        key = self._make_key(source_lang, style_preset, text)
        if key is None:
            return None

        with self._lock:
            cached = self._memory.get(key)
            if cached is not None:
                self._memory.move_to_end(key)
                return cached

            if self._conn is None:
                return None

            try:
                row = self._conn.execute(
                    """
                    SELECT translated_text
                    FROM translations
                    WHERE source_lang = ? AND style_preset = ? AND normalized_text = ?
                    """,
                    key,
                ).fetchone()
            except sqlite3.Error:
                return None

            if row and row[0]:
                translated = str(row[0])
                self._put_memory_locked(key, translated)
                return translated
            return None

    def set(
        self,
        source_lang: SourceLang,
        style_preset: str,
        text: str,
        translated: str,
    ) -> None:
        key = self._make_key(source_lang, style_preset, text)
        cleaned_translated = str(translated or "").strip()
        if key is None or not cleaned_translated:
            return

        now = time.time()
        with self._lock:
            self._put_memory_locked(key, cleaned_translated)
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO translations
                        (source_lang, style_preset, normalized_text, translated_text, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (key[0], key[1], key[2], cleaned_translated, now),
                )
                self._conn.commit()
            except sqlite3.Error:
                pass

    def clear(self) -> None:
        with self._lock:
            self._memory.clear()
            if self._conn is None:
                return
            try:
                self._conn.execute("DELETE FROM translations")
                self._conn.commit()
            except sqlite3.Error:
                pass

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None

    def __enter__(self) -> "CacheManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
