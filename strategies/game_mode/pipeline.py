from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import difflib
import logging
import sys
import threading
import time
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from cache_manager import CacheManager
from capture import ScreenCapturer, compute_thumbnail_gray, compute_thumbnail_mad
from models import AppConfig, BBox, OCRLine, SourceLang, TextBlock, TranslateMode
from ocr_engine import DEFAULT_MIN_CONFIDENCE, OCREngine, filter_ocr_lines
from pipeline import TranslationPipeline
from strategies.game_mode.anti_flicker import (
    FUZZY_CACHE_MIN_LEN,
    FUZZY_CACHE_MIN_RATIO,
    HUDStabilizer,
    ShortTermHUDCache,
    _normalize_hud_text,
    compute_changed_pixel_ratio,
    compute_patch_mad,
    extract_bbox_gray_patch,
    extract_foreground_mask,
)
from strategies.game_mode.color_sampler import (
    classify_block_background,
    detect_panel_bounds,
    sample_hud_edge_colors,
)
from strategies.game_mode.hud_merger import merge_hud_lines
from strategies.game_mode.models import GameHUDBlock
from translator import (
    MIN_CLOUD_INTERVAL_SECONDS,
    REGION_MIN_CLOUD_INTERVAL_SECONDS,
    SmartTranslator,
)

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

GAME_POLL_INTERVAL_SECONDS = 0.06       # 60ms fast solid_bg anti-ghosting poll
GAME_OCR_INTERVAL_SECONDS = 0.22
GAME_FULLSCREEN_OCR_INTERVAL_SECONDS = 0.32
GAME_MOTION_THRESHOLD = 2.2
CAMERA_PAN_PIXEL_RATIO = 0.35           # > 35% pixels changing -> camera pan, defer OCR
CAMERA_PAN_SETTLE_SECONDS = 0.15        # wait 150ms after camera pan before OCR
BLOCK_PIXEL_CHANGE_MAD = 12.0           # fast 60ms eviction threshold for solid_bg tooltips
POST_API_SOLID_MAD_MULTIPLIER = 2.0     # relaxed post-API threshold for hover/glow on static menus
TRANSPARENT_HUD_MISSING_TICKS = 4       # require 4 consecutive missed OCR ticks before removing 3D HUD
TRANSPARENT_HUD_MISS_TTL_SECONDS = 1.8  # or 1.8s miss grace TTL for 3D transparent HUD
GAME_API_DEBOUNCE_SECONDS = 0.22        # wait ~220ms / 2 ticks before spending API tokens on new text
GAME_DEBOUNCE_STALE_SECONDS = 1.2
GAME_IN_FLIGHT_TTL_SECONDS = 10.0       # hard safety TTL so no text can ever be stuck in-flight
GAME_MAX_CHUNK_SIZE = 7                 # progressive chunking (6-8 blocks/chunk) for fast Journal/Inventory
GAME_LLM_TIMEOUT_SECONDS = 2.5          # hard timeout before non-silent fallback to Google Translate batch
GAME_FAST_GOOGLE_MIN_INTERVAL = 0.35    # safe pacing for Google Translate batch in fast Game Mode
GAME_FREE_FALLBACK_MIN_INTERVAL = 0.55
GAME_FULLSCREEN_MAX_OCR_WIDTH = 1600    # sharper OCR for small tooltips in live auto-scan
GAME_SNAPSHOT_MAX_OCR_WIDTH = 1920      # full-HD sharpness for Alt+Q On-Demand Snapshot
GAME_SHORT_TEXT_MAX_LEN = 3             # drop low-confidence <=3 char hotbar icon misreads
GAME_SHORT_TEXT_MIN_CONFIDENCE = 0.72
GAME_SHUTDOWN_JOIN_TIMEOUT = 0.35


def _get_cursor_physical_pos() -> tuple[int, int] | None:
    """Return current cursor (x, y) in physical screen pixels on Windows (fast, thread-safe)."""
    if sys.platform != "win32":
        return None
    try:
        pt = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except Exception:
        pass
    return None


def _resize_bgr_for_game_ocr(image_bgr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    orig_h, orig_w = image_bgr.shape[:2]
    ys = np.linspace(0, max(0, orig_h - 1), new_h).astype(np.intp)
    xs = np.linspace(0, max(0, orig_w - 1), new_w).astype(np.intp)
    return np.ascontiguousarray(image_bgr[np.ix_(ys, xs)])


def filter_game_short_noise_lines(
    lines: list[OCRLine],
    *,
    max_short_len: int = GAME_SHORT_TEXT_MAX_LEN,
    min_short_confidence: float = GAME_SHORT_TEXT_MIN_CONFIDENCE,
) -> list[OCRLine]:
    """Filter out low-confidence short (<=3 char) detections that are usually hotbar icon misreads."""
    if not lines:
        return []
    out: list[OCRLine] = []
    for ln in lines:
        cleaned = str(ln.text or "").strip()
        if not cleaned:
            continue
        if len(cleaned) <= max_short_len and float(ln.confidence) < min_short_confidence:
            continue
        out.append(ln)
    return out


def _prioritize_and_chunk_blocks(
    blocks: list[GameHUDBlock],
    cursor_pos: tuple[int, int] | None,
    chunk_size: int = GAME_MAX_CHUNK_SIZE,
) -> list[list[GameHUDBlock]]:
    """Order blocks prioritizing paragraphs & items nearest to cursor, then split into chunks of 6-8."""
    if not blocks:
        return []
    size = max(1, int(chunk_size))
    if len(blocks) <= size:
        return [list(blocks)]

    def _priority_key(blk: GameHUDBlock) -> tuple[int, float, int, int]:
        cx, cy = blk.bbox.center
        if cursor_pos is not None:
            dist = ((cx - cursor_pos[0]) ** 2 + (cy - cursor_pos[1]) ** 2) ** 0.5
        else:
            dist = float(blk.bbox.y)
        # Prioritize tooltip paragraphs & blocks near cursor (< 360px) first
        near_cursor = 0 if (cursor_pos is not None and dist <= 360.0) else 1
        para_rank = 0 if blk.is_paragraph else 1
        return (near_cursor, float(para_rank * 200.0 + dist), blk.bbox.y, blk.bbox.x)

    ordered = sorted(blocks, key=_priority_key)
    return [ordered[i : i + size] for i in range(0, len(ordered), size)]


@dataclass
class _ActiveEntry:
    block: GameHUDBlock
    gray_patch: Any
    fg_mask: Any = None
    missing_ocr_streak: int = 0
    last_seen_ts: float = 0.0


@dataclass(frozen=True)
class _GameWorkJob:
    session_id: int
    mode: TranslateMode
    region_logical: tuple[int, int, int, int] | None
    screen_origin_logical: tuple[int, int]
    dpr: float
    config: AppConfig
    force_scan: bool = False


class GameTranslationPipeline(QObject):
    """Production-hardened Game Mode translation pipeline with anti-flicker, progressive chunking,
    fast translation + non-silent fallback, and On-Demand Snapshot (Alt+Q).

    Key guarantees:
    - Camera-pan guard (>35% screen change defers OCR until 150ms settle).
    - Background classification: ``solid_bg`` uses 60ms MAD eviction; ``transparent_hud`` is NEVER
      evicted by 3D background pixel MAD and only disappears after 2 consecutive missed OCR ticks.
    - Progressive chunking (6-8 blocks/chunk, cursor & paragraph priority) + 2-tier RAM/SQLite
      cache with >=90% fuzzy match + TTL-safe in-flight dedup (never stuck on error/timeout).
    - Fast Game Translation mode (default ON: ~300ms Google Translate batch with cache & safe pacing;
      or Cloud/Ollama with hard 2.5s timeout -> instant non-silent fallback to Google batch).
    - On-Demand Snapshot (Alt+Q): single high-res capture (up to 1920px), zero motion/MAD interference,
      pinned overlay dismissed instantly on Alt+Q / Esc / Tab; works even with Auto-Scan turned off.
    """

    blocks_ready = pyqtSignal(list, float)
    clear_requested = pyqtSignal()
    status_changed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    stats_updated = pyqtSignal(str, int)

    def __init__(
        self,
        config: AppConfig,
        capturer: ScreenCapturer | None = None,
        ocr_engine: OCREngine | None = None,
        translator: SmartTranslator | None = None,
        cache: CacheManager | None = None,
        hud_cache: ShortTermHUDCache | None = None,
        stabilizer: HUDStabilizer | None = None,
        poll_interval_sec: float = GAME_POLL_INTERVAL_SECONDS,
        ocr_interval_sec: float = GAME_OCR_INTERVAL_SECONDS,
        block_change_mad_threshold: float = BLOCK_PIXEL_CHANGE_MAD,
        api_debounce_sec: float = GAME_API_DEBOUNCE_SECONDS,
        fast_game_translate: bool = True,
        llm_timeout_sec: float = GAME_LLM_TIMEOUT_SECONDS,
        chunk_size: int = GAME_MAX_CHUNK_SIZE,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._config: AppConfig = AppConfig.from_dict(config.to_dict())
        self._capturer: ScreenCapturer = capturer if capturer is not None else ScreenCapturer()
        self._ocr: OCREngine = ocr_engine if ocr_engine is not None else OCREngine()
        self._hud_cache: ShortTermHUDCache = hud_cache if hud_cache is not None else ShortTermHUDCache()
        self._stabilizer: HUDStabilizer = stabilizer if stabilizer is not None else HUDStabilizer()
        self._poll_interval_sec = max(0.02, float(poll_interval_sec))
        self._ocr_interval_sec = max(0.05, float(ocr_interval_sec))
        self._block_change_mad_threshold = max(2.0, float(block_change_mad_threshold))
        self._api_debounce_sec = max(0.0, float(api_debounce_sec))
        self._fast_game_translate = bool(fast_game_translate)
        self._llm_timeout_sec = max(0.2, float(llm_timeout_sec))
        self._chunk_size = max(1, int(chunk_size))

        game_tr_cfg = self._make_game_translator_config(self._config)
        if translator is not None:
            self._translator: SmartTranslator = translator
            self._cache: CacheManager | None = cache if cache is not None else getattr(translator, "cache", None)
            self._owns_translator = False
        else:
            self._cache = cache if cache is not None else CacheManager()
            self._translator = SmartTranslator(game_tr_cfg, cache=self._cache)
            self._owns_translator = True

        self._warm_hud_cache_from_sqlite()

        self._lock = threading.Lock()
        self._watcher_cond = threading.Condition(self._lock)
        self._worker_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._watcher_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._translate_executor: ThreadPoolExecutor | None = None
        self._llm_guard_executor: ThreadPoolExecutor | None = None

        self._mode: TranslateMode = TranslateMode.IDLE
        self._last_active_mode: TranslateMode = TranslateMode.IDLE
        self._paused: bool = False
        self._region_logical: tuple[int, int, int, int] | None = None
        self._screen_origin_logical: tuple[int, int] = (0, 0)
        self._dpr: float = 1.0

        self._generation: int = 0
        self._frame_id: int = 0
        self._session_id: int = 0
        self._last_emitted_session: int = -1
        self._overlay_cleared: bool = True
        self._force_scan: bool = False
        self._pending_job: _GameWorkJob | None = None
        self._ocr_busy: bool = False
        self._last_emitted_status: str = "idle"
        self._last_cloud_request_ts: float = 0.0

        # On-Demand Snapshot (Alt+Q) state
        self._snapshot_pinned: bool = False
        self._snapshot_id: int = 0
        self._snapshot_entries: list[_ActiveEntry] = []

        # Active displayed blocks paired with their underlying pixel patch & foreground stroke mask
        self._active_entries: list[_ActiveEntry] = []
        self._latest_frame: tuple[Any, BBox] | None = None
        # Quota protection: TTL-protected in-flight dedup (never permanently stuck!) & debounce
        self._in_flight_texts: dict[tuple[str, str], float] = {}
        self._debounce_seen: dict[tuple[str, str], tuple[float, int, float]] = {}
        self._debounce_recheck_due_ts: float = 0.0

    @staticmethod
    def _make_game_translator_config(cfg: AppConfig) -> AppConfig:
        data = cfg.to_dict()
        data["style_preset"] = "game_ui"
        return AppConfig.from_dict(data)

    def _warm_hud_cache_from_sqlite(self, limit: int = 500) -> None:
        if self._cache is None:
            return
        conn = getattr(self._cache, "_conn", None)
        if conn is None:
            return
        try:
            rows = conn.execute(
                """
                SELECT source_lang, normalized_text, translated_text
                FROM translations
                WHERE style_preset = 'game_ui'
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            for lang_str, src_text, tr_text in reversed(rows):
                if src_text and tr_text:
                    self._hud_cache.set(SourceLang.from_value(lang_str), str(src_text), str(tr_text))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Properties (parity with TranslationPipeline + Snapshot state)
    # ------------------------------------------------------------------

    @property
    def mode(self) -> TranslateMode:
        with self._lock:
            return self._mode

    @property
    def last_active_mode(self) -> TranslateMode:
        with self._lock:
            return self._last_active_mode

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def is_snapshot_pinned(self) -> bool:
        with self._lock:
            return self._snapshot_pinned

    @property
    def is_active(self) -> bool:
        with self._lock:
            if self._stop_event.is_set():
                return False
            if self._snapshot_pinned:
                return True
            return self._mode != TranslateMode.IDLE and not self._paused

    @property
    def active_region_logical(self) -> tuple[int, int, int, int] | None:
        with self._lock:
            return self._region_logical

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def is_output_current(self) -> bool:
        with self._lock:
            if self._stop_event.is_set():
                return False
            if self._snapshot_pinned:
                return True
            return (
                self._mode != TranslateMode.IDLE
                and not self._paused
                and self._last_emitted_session == self._session_id
            )

    def set_fast_game_translate(self, enabled: bool) -> None:
        with self._lock:
            self._fast_game_translate = bool(enabled)

    # ------------------------------------------------------------------
    # Public Control API (Auto-Scan + On-Demand Snapshot Alt+Q)
    # ------------------------------------------------------------------

    def _reset_runtime_state_locked(self) -> None:
        self._active_entries = []
        self._latest_frame = None
        self._in_flight_texts.clear()
        self._debounce_seen.clear()
        self._debounce_recheck_due_ts = 0.0
        self._overlay_cleared = True

    def start_fullscreen(self, dpr: float = 1.0) -> None:
        if self._stop_event.is_set():
            return
        scale = float(dpr) if dpr and dpr > 0 else 1.0
        self._stabilizer.reset()
        with self._lock:
            self._dpr = scale
            self._snapshot_pinned = False
            self._snapshot_id += 1
            self._snapshot_entries = []
            self._mode = TranslateMode.FULLSCREEN
            self._last_active_mode = TranslateMode.FULLSCREEN
            self._region_logical = None
            self._paused = False
            self._generation += 1
            self._frame_id += 1
            self._session_id += 1
            self._pending_job = None
            self._reset_runtime_state_locked()
            self._force_scan = True
            self._ensure_threads_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()
        self._emit_status("active")

    def start_region(
        self,
        region_logical: tuple[int, int, int, int],
        dpr: float = 1.0,
        screen_origin_logical: tuple[int, int] = (0, 0),
    ) -> None:
        if self._stop_event.is_set():
            return
        scale = float(dpr) if dpr and dpr > 0 else 1.0
        rx, ry, rw, rh = (
            int(region_logical[0]),
            int(region_logical[1]),
            max(1, int(region_logical[2])),
            max(1, int(region_logical[3])),
        )
        origin = (int(screen_origin_logical[0]), int(screen_origin_logical[1]))
        self._stabilizer.reset()
        with self._lock:
            self._dpr = scale
            self._snapshot_pinned = False
            self._snapshot_id += 1
            self._snapshot_entries = []
            self._mode = TranslateMode.REGION
            self._last_active_mode = TranslateMode.REGION
            self._region_logical = (rx, ry, rw, rh)
            self._screen_origin_logical = origin
            self._paused = False
            self._generation += 1
            self._frame_id += 1
            self._session_id += 1
            self._pending_job = None
            self._reset_runtime_state_locked()
            self._force_scan = True
            self._ensure_threads_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()
        self._emit_status("active")

    def trigger_snapshot(
        self,
        dpr: float = 1.0,
        region_logical: tuple[int, int, int, int] | None = None,
        screen_origin_logical: tuple[int, int] = (0, 0),
    ) -> None:
        """On-Demand Snapshot (Alt+Q): capture 1 static high-res frame, OCR all text cleanly
        without motion/MAD interference, translate in progressive chunks, and pin overlay.
        Works even when Auto-Scan is disabled/paused.
        """
        if self._stop_event.is_set():
            return
        scale = float(dpr) if dpr and dpr > 0 else 1.0
        with self._lock:
            self._dpr = scale
            self._snapshot_pinned = True
            self._snapshot_id += 1
            my_snap_id = self._snapshot_id
            self._snapshot_entries = []
            self._pending_job = None
            cfg = self._config
            use_region = region_logical
            origin = (int(screen_origin_logical[0]), int(screen_origin_logical[1]))
            self._ensure_executors_locked()
            executor = self._translate_executor
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()

        self._emit_status("busy")
        if executor is not None:
            executor.submit(
                self._run_snapshot_worker,
                my_snap_id,
                scale,
                use_region,
                origin,
                cfg,
            )

    def dismiss_snapshot(self) -> bool:
        """Dismiss pinned On-Demand Snapshot overlay immediately (Alt+Q / Esc / Tab)."""
        with self._lock:
            if not self._snapshot_pinned:
                return False
            self._snapshot_pinned = False
            self._snapshot_id += 1
            self._snapshot_entries = []
            self._overlay_cleared = True
            is_auto_running = self._mode != TranslateMode.IDLE and not self._paused
            if is_auto_running:
                self._force_scan = True
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()

        self._emit_clear()
        self._emit_status("active" if is_auto_running else "idle")
        return True

    def pause(self) -> None:
        self._stabilizer.reset()
        with self._lock:
            if self._mode != TranslateMode.IDLE:
                self._last_active_mode = self._mode
            self._paused = True
            self._snapshot_pinned = False
            self._snapshot_id += 1
            self._snapshot_entries = []
            self._generation += 1
            self._frame_id += 1
            self._pending_job = None
            self._force_scan = False
            self._reset_runtime_state_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()
        self._emit_status("paused")

    def resume(self, dpr: float | None = None) -> TranslateMode:
        if self._stop_event.is_set():
            return TranslateMode.IDLE
        self._stabilizer.reset()
        with self._lock:
            if dpr is not None and dpr > 0:
                self._dpr = float(dpr)
            if self._last_active_mode == TranslateMode.REGION and self._region_logical is not None:
                self._mode = TranslateMode.REGION
            elif self._last_active_mode == TranslateMode.FULLSCREEN:
                self._mode = TranslateMode.FULLSCREEN
            else:
                self._mode = TranslateMode.FULLSCREEN
                self._last_active_mode = TranslateMode.FULLSCREEN

            self._paused = False
            self._snapshot_pinned = False
            self._snapshot_id += 1
            self._snapshot_entries = []
            self._generation += 1
            self._frame_id += 1
            self._session_id += 1
            self._pending_job = None
            self._reset_runtime_state_locked()
            self._force_scan = True
            resumed_mode = self._mode
            self._ensure_threads_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()
        self._emit_status("active")
        return resumed_mode

    def stop_to_idle(self) -> None:
        self._stabilizer.reset()
        with self._lock:
            self._mode = TranslateMode.IDLE
            self._paused = False
            self._snapshot_pinned = False
            self._snapshot_id += 1
            self._snapshot_entries = []
            self._generation += 1
            self._frame_id += 1
            self._pending_job = None
            self._force_scan = False
            self._reset_runtime_state_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()
        self._emit_status("idle")

    def update_config(self, config: AppConfig) -> None:
        new_cfg = AppConfig.from_dict(config.to_dict())
        with self._lock:
            prev = self._config
            self._config = new_cfg
            lang_changed = prev.source_lang != new_cfg.source_lang
            translation_changed = (
                lang_changed
                or prev.provider != new_cfg.provider
                or prev.model_name != new_cfg.model_name
                or prev.api_key != new_cfg.api_key
                or prev.api_base_url != new_cfg.api_base_url
                or prev.use_local_mode != new_cfg.use_local_mode
                or prev.local_ollama_url != new_cfg.local_ollama_url
                or prev.local_ollama_model != new_cfg.local_ollama_model
            )
            active_now = self._mode != TranslateMode.IDLE and not self._paused
            if translation_changed:
                self._stabilizer.reset()
                if lang_changed:
                    self._hud_cache.clear()
                if active_now:
                    self._generation += 1
                    self._frame_id += 1
                    self._session_id += 1
                    self._pending_job = None
                    self._reset_runtime_state_locked()
                    self._force_scan = True
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()

        if self._owns_translator:
            self._translator.update_config(self._make_game_translator_config(new_cfg))
        self._emit_stats()

    def get_runtime_stats(self) -> dict[str, Any]:
        fn = getattr(self._translator, "get_runtime_stats", None)
        if callable(fn):
            try:
                stats = fn()
                if isinstance(stats, dict):
                    return stats
            except Exception:
                pass
        with self._lock:
            cfg = self._config
            fast = self._fast_game_translate
        if cfg.use_local_mode:
            label = f"Ollama Local ({cfg.local_ollama_model})"
        elif fast:
            label = "Game Fast Batch (Google + Cache)"
        else:
            label = cfg.effective_provider()
        return {
            "source_label": label,
            "requests_today": 0,
            "active_cooldowns": 0,
            "pool_size": len(cfg.get_api_keys()),
            "is_local": cfg.is_local_effective(),
        }

    def test_connection(self, config: AppConfig) -> tuple[bool, str]:
        return self._translator.test_connection(config)

    def shutdown(self) -> None:
        self._stop_event.set()
        self._stabilizer.reset()
        with self._lock:
            self._mode = TranslateMode.IDLE
            self._paused = False
            self._snapshot_pinned = False
            self._snapshot_id += 1
            self._snapshot_entries = []
            self._generation += 1
            self._frame_id += 1
            self._pending_job = None
            self._force_scan = False
            self._reset_runtime_state_locked()
            watcher = self._watcher_thread
            worker = self._worker_thread
            executor = self._translate_executor
            guard_exec = self._llm_guard_executor
            self._translate_executor = None
            self._llm_guard_executor = None
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()

        for ex in (executor, guard_exec):
            if ex is not None:
                try:
                    ex.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass

        current = threading.current_thread()
        deadline = time.monotonic() + GAME_SHUTDOWN_JOIN_TIMEOUT
        for thread in (watcher, worker):
            if thread is not None and thread.is_alive() and thread is not current:
                remaining = max(0.01, deadline - time.monotonic())
                thread.join(timeout=remaining)

        try:
            self._capturer.close()
        except Exception:
            pass

        if self._owns_translator:
            session = getattr(self._translator, "_session", None)
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
            if self._cache is not None:
                try:
                    self._cache.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Internals: Executors, Quota Protection, & Background Stability
    # ------------------------------------------------------------------

    def _ensure_executors_locked(self) -> None:
        if self._translate_executor is None:
            self._translate_executor = ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="lumentrans-game-translate",
            )
        if self._llm_guard_executor is None:
            self._llm_guard_executor = ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="lumentrans-game-llm-guard",
            )

    def _ensure_threads_locked(self) -> None:
        self._ensure_executors_locked()
        if self._watcher_thread is None or not self._watcher_thread.is_alive():
            self._watcher_thread = threading.Thread(
                target=self._watcher_loop,
                name="lumentrans-game-watcher",
                daemon=True,
            )
            self._watcher_thread.start()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="lumentrans-game-ocr",
                daemon=True,
            )
            self._worker_thread.start()

    def _is_session_active_locked(self, session_id: int) -> bool:
        return (
            not self._stop_event.is_set()
            and not self._snapshot_pinned
            and self._session_id == session_id
            and not self._paused
            and self._mode != TranslateMode.IDLE
        )

    def _is_session_active(self, session_id: int) -> bool:
        if self._stop_event.is_set():
            return False
        with self._lock:
            return self._is_session_active_locked(session_id)

    def _is_snapshot_active(self, snap_id: int) -> bool:
        if self._stop_event.is_set():
            return False
        with self._lock:
            return self._snapshot_pinned and self._snapshot_id == snap_id

    def _prune_expired_in_flight_locked(self, now: float) -> None:
        expired = [
            k for k, ts in self._in_flight_texts.items()
            if (now - ts) >= GAME_IN_FLIGHT_TTL_SECONDS
        ]
        for k in expired:
            del self._in_flight_texts[k]

    def _is_in_flight_locked(self, lang: SourceLang, text: str, now: float) -> bool:
        self._prune_expired_in_flight_locked(now)
        norm = _normalize_hud_text(text)
        if not norm:
            return False
        lang_val = SourceLang.from_value(lang).value
        if (lang_val, norm) in self._in_flight_texts:
            return True
        if len(norm) >= FUZZY_CACHE_MIN_LEN:
            for flang, ftext in self._in_flight_texts.keys():
                if flang != lang_val or len(ftext) < FUZZY_CACHE_MIN_LEN:
                    continue
                if difflib.SequenceMatcher(None, norm, ftext).ratio() >= FUZZY_CACHE_MIN_RATIO:
                    return True
        return False

    def _filter_debounced_blocks_locked(
        self,
        uncached: list[GameHUDBlock],
        lang: SourceLang,
        now: float,
    ) -> tuple[list[GameHUDBlock], bool]:
        lang_val = SourceLang.from_value(lang).value

        stale_keys = [
            k for k, (_first, _cnt, last) in self._debounce_seen.items()
            if (now - last) > GAME_DEBOUNCE_STALE_SECONDS
        ]
        for k in stale_keys:
            del self._debounce_seen[k]

        if self._api_debounce_sec <= 0.0:
            return (list(uncached), False)

        ready: list[GameHUDBlock] = []
        waiting = False
        for blk in uncached:
            norm = _normalize_hud_text(blk.original_text)
            if not norm:
                continue
            key = (lang_val, norm)
            rec = self._debounce_seen.get(key)
            if rec is None:
                self._debounce_seen[key] = (now, 1, now)
                waiting = True
            else:
                first_ts, count, _last_ts = rec
                new_count = count + 1
                self._debounce_seen[key] = (first_ts, new_count, now)
                if new_count >= 2 or (now - first_ts) >= self._api_debounce_sec:
                    ready.append(blk)
                else:
                    waiting = True

        if waiting:
            self._debounce_recheck_due_ts = now + self._api_debounce_sec
        return (ready, waiting)

    def _evict_ghost_blocks_from_frame(
        self,
        frame_bgr: Any,
        frame_bbox: BBox,
        cur_session: int,
        dpr: float,
    ) -> bool:
        """60ms anti-ghosting check:
        - NEVER evicts ``transparent_hud`` blocks (3D scene behind HUD always changes when rotating camera!).
        - ONLY evicts ``solid_bg`` blocks (tooltips/menus) immediately when their underlying pixels change.
        - Never cancels in-flight translations for other still-stationary blocks.
        """
        with self._lock:
            self._latest_frame = (frame_bgr, frame_bbox)
            if self._snapshot_pinned or not self._active_entries or self._session_id != cur_session:
                return False
            entries_snapshot = list(self._active_entries)

        surviving: list[_ActiveEntry] = []
        evicted_any = False

        for entry in entries_snapshot:
            blk = entry.block
            if blk.bg_type == "transparent_hud":
                # 3D transparent HUD: NEVER evict by raw RGB MAD!
                surviving.append(entry)
                continue

            if entry.gray_patch is None:
                surviving.append(entry)
                continue

            curr_patch = extract_bbox_gray_patch(
                frame_bgr,
                blk.bbox,
                offset_x=frame_bbox.x,
                offset_y=frame_bbox.y,
            )
            mad = compute_patch_mad(entry.gray_patch, curr_patch)
            if mad >= self._block_change_mad_threshold:
                evicted_any = True
            else:
                surviving.append(entry)

        if not evicted_any:
            return False

        surviving_blocks = [e.block for e in surviving]
        with self._lock:
            if not self._is_session_active_locked(cur_session):
                return False
            self._active_entries = surviving
            self._overlay_cleared = len(surviving_blocks) == 0

        self._stabilizer.commit(surviving_blocks)

        if surviving_blocks:
            self._emit_blocks(surviving_blocks, dpr, cur_session)
        else:
            self._emit_clear()
        return True

    def _sleep_watcher(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        deadline = time.monotonic() + seconds
        with self._lock:
            while not self._stop_event.is_set():
                if self._force_scan or self._paused or self._mode == TranslateMode.IDLE or self._snapshot_pinned:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return
                self._watcher_cond.wait(timeout=remaining)

    def _emit_status(self, status: str) -> None:
        if self._stop_event.is_set():
            return
        with self._lock:
            if status == self._last_emitted_status:
                return
            self._last_emitted_status = status
        try:
            self.status_changed.emit(status)
        except RuntimeError:
            pass

    def _emit_clear(self) -> None:
        if self._stop_event.is_set():
            return
        try:
            self.clear_requested.emit()
        except RuntimeError:
            pass

    def _emit_blocks(
        self,
        blocks: list[GameHUDBlock],
        dpr: float,
        session_id: int,
        *,
        is_snapshot: bool = False,
        snap_id: int = -1,
    ) -> bool:
        with self._lock:
            if is_snapshot:
                if not (not self._stop_event.is_set() and self._snapshot_pinned and self._snapshot_id == snap_id):
                    return False
            else:
                if not self._is_session_active_locked(session_id):
                    return False
                self._last_emitted_session = session_id
            self._overlay_cleared = len(blocks) == 0
        try:
            self.blocks_ready.emit(blocks, float(dpr))
            return True
        except RuntimeError:
            return False

    def _emit_error(self, message: str) -> None:
        if self._stop_event.is_set():
            return
        try:
            self.error_occurred.emit(str(message))
        except RuntimeError:
            pass

    def _emit_stats(self) -> None:
        if self._stop_event.is_set():
            return
        stats = self.get_runtime_stats()
        source_label = str(stats.get("source_label", "") or "")
        try:
            requests_today = int(stats.get("requests_today", 0) or 0)
        except (TypeError, ValueError):
            requests_today = 0
        try:
            self.stats_updated.emit(source_label, requests_today)
        except RuntimeError:
            pass

    def _capture_current_frame(
        self,
        mode: TranslateMode,
        region_logical: tuple[int, int, int, int] | None,
        screen_origin_logical: tuple[int, int],
        dpr: float,
    ) -> tuple[Any, BBox]:
        if mode == TranslateMode.REGION and region_logical is not None:
            mon_bbox = self._capturer.get_primary_monitor_bbox()
            capture_bbox = TranslationPipeline.logical_to_physical_bbox(
                region_logical=region_logical,
                dpr=dpr,
                screen_origin_logical=screen_origin_logical,
                monitor_bbox=mon_bbox,
            )
            img = self._capturer.capture_region(capture_bbox)
            return (img, capture_bbox)
        return self._capturer.capture_fullscreen()

    def _run_ocr(
        self,
        image_bgr: Any,
        capture_bbox: BBox,
        mode: TranslateMode,
        dpr: float,
        cfg: AppConfig,
        *,
        max_width: int = GAME_FULLSCREEN_MAX_OCR_WIDTH,
    ) -> list[OCRLine]:
        """Run Game Mode OCR at up to ``max_width`` (1600px auto / 1920px snapshot) in fullscreen
        and native 100% resolution in region mode, filtering low-confidence <=3-char hotbar noise.
        """
        is_fullscreen = mode == TranslateMode.FULLSCREEN

        if isinstance(self._ocr, OCREngine):
            arr = np.asarray(image_bgr)
            if arr.size == 0 or arr.ndim < 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
                return []
            orig_h, orig_w = int(arr.shape[0]), int(arr.shape[1])

            if is_fullscreen and orig_w > max_width:
                new_w = int(max_width)
                new_h = max(2, int(round(orig_h * (float(max_width) / float(orig_w)))))
                ocr_input = _resize_bgr_for_game_ocr(arr, new_w, new_h)
                scale_x = float(orig_w) / float(new_w)
                scale_y = float(orig_h) / float(new_h)
                scaled_lines = self._ocr.recognize(
                    ocr_input,
                    cfg.source_lang,
                    offset_x=0,
                    offset_y=0,
                    min_confidence=DEFAULT_MIN_CONFIDENCE,
                    is_fullscreen=False,
                    dpr=dpr,
                    filter_noise=False,
                )
                raw_lines = [
                    OCRLine(
                        text=ln.text,
                        bbox=BBox.from_xyxy(
                            ln.bbox.x * scale_x,
                            ln.bbox.y * scale_y,
                            ln.bbox.x2 * scale_x,
                            ln.bbox.y2 * scale_y,
                        ).offset(capture_bbox.x, capture_bbox.y),
                        confidence=ln.confidence,
                    )
                    for ln in scaled_lines
                ]
            else:
                raw_lines = self._ocr.recognize(
                    arr,
                    cfg.source_lang,
                    offset_x=capture_bbox.x,
                    offset_y=capture_bbox.y,
                    min_confidence=DEFAULT_MIN_CONFIDENCE,
                    is_fullscreen=False,
                    dpr=dpr,
                    filter_noise=False,
                )

            filtered = filter_ocr_lines(
                raw_lines,
                min_confidence=DEFAULT_MIN_CONFIDENCE,
                dpr=dpr,
                is_fullscreen=is_fullscreen,
                screen_bbox=capture_bbox,
            )
            return filter_game_short_noise_lines(filtered)

        raw_lines = self._ocr.recognize(
            image_bgr,
            cfg.source_lang,
            offset_x=capture_bbox.x,
            offset_y=capture_bbox.y,
        )
        filtered = filter_ocr_lines(
            raw_lines,
            min_confidence=DEFAULT_MIN_CONFIDENCE,
            dpr=dpr,
            is_fullscreen=is_fullscreen,
            screen_bbox=capture_bbox,
        )
        return filter_game_short_noise_lines(filtered)

    def _lookup_two_tier_cache(self, lang: SourceLang, text: str) -> str | None:
        hit = self._hud_cache.get(lang, text, allow_fuzzy=True)
        if hit:
            return hit
        if self._cache is not None:
            sql_hit = self._cache.get(lang, "game_ui", text)
            if sql_hit:
                self._hud_cache.set(lang, text, sql_hit)
                return sql_hit
        return None

    def _build_candidates_from_frame(
        self,
        curr_img: Any,
        capture_bbox: BBox,
        ocr_lines: list[OCRLine],
        cfg: AppConfig,
    ) -> list[GameHUDBlock]:
        hud_groups, button_bboxes = merge_hud_lines(
            ocr_lines,
            cfg.source_lang,
            frame_bbox=capture_bbox,
            image_bgr=curr_img,
            offset_x=capture_bbox.x,
            offset_y=capture_bbox.y,
        )
        candidates: list[GameHUDBlock] = []
        for grp in hud_groups:
            blk = grp.block
            bg_rgb, fg_rgb = sample_hud_edge_colors(
                image_bgr=curr_img,
                bbox=blk.bbox,
                offset_x=capture_bbox.x,
                offset_y=capture_bbox.y,
            )
            bg_type, _std = classify_block_background(
                image_bgr=curr_img,
                bbox=blk.bbox,
                offset_x=capture_bbox.x,
                offset_y=capture_bbox.y,
            )
            panel_bounds: BBox | None = None
            if bg_type == "solid_bg":
                panel_bounds = detect_panel_bounds(
                    image_bgr=curr_img,
                    bbox=blk.bbox,
                    bg_rgb=bg_rgb,
                    offset_x=capture_bbox.x,
                    offset_y=capture_bbox.y,
                )
            cached_tr = self._lookup_two_tier_cache(cfg.source_lang, blk.text)
            candidates.append(
                GameHUDBlock(
                    id=blk.id,
                    original_text=blk.text,
                    translated_text=cached_tr or "",
                    bbox=blk.bbox,
                    bg_color=bg_rgb,
                    fg_color=fg_rgb,
                    align=grp.align,
                    expand_dir=grp.expand_dir,
                    max_expand_left_px=grp.max_expand_left_px,
                    max_expand_right_px=grp.max_expand_right_px,
                    obstacle_bboxes=list(button_bboxes),
                    is_paragraph=grp.is_paragraph,
                    line_count=blk.line_count,
                    avg_line_height=grp.avg_line_height,
                    bg_type=bg_type,
                    panel_bounds=panel_bounds,
                )
            )
        return candidates

    # ------------------------------------------------------------------
    # Thread 1: Game Frame Watcher (Camera-Pan Guard + 60ms Solid-BG Eviction)
    # ------------------------------------------------------------------

    def _watcher_loop(self) -> None:
        prev_thumb: Any = None
        last_session_id: int = -1
        last_dispatch_ts: float = 0.0
        camera_pan_until: float = 0.0
        dirty: bool = False

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    while not self._stop_event.is_set() and (
                        self._mode == TranslateMode.IDLE or self._paused or self._snapshot_pinned
                    ):
                        prev_thumb = None
                        dirty = False
                        camera_pan_until = 0.0
                        self._watcher_cond.wait(timeout=0.2)

                    if self._stop_event.is_set():
                        break

                    cur_session = self._session_id
                    mode = self._mode
                    region_logical = self._region_logical
                    screen_origin_logical = self._screen_origin_logical
                    dpr = self._dpr
                    cfg = self._config
                    force_scan = self._force_scan
                    debounce_due = self._debounce_recheck_due_ts
                    if force_scan:
                        self._force_scan = False

                if force_scan or cur_session != last_session_id:
                    prev_thumb = None
                    dirty = False
                    camera_pan_until = 0.0
                    last_session_id = cur_session

                tick_start = time.monotonic()
                try:
                    frame_bgr, frame_bbox = self._capture_current_frame(
                        mode=mode,
                        region_logical=region_logical,
                        screen_origin_logical=screen_origin_logical,
                        dpr=dpr,
                    )
                    curr_thumb = compute_thumbnail_gray(frame_bgr)
                except Exception as exc:
                    logger.warning("Game watcher capture failed: %s", exc)
                    self._emit_error(f"Lỗi chụp màn hình Game Mode: {exc}")
                    self._sleep_watcher(self._poll_interval_sec)
                    continue

                now = time.monotonic()

                # Instant (<60ms) eviction ONLY for solid_bg tooltips (transparent_hud is NEVER touched!)
                if self._evict_ghost_blocks_from_frame(frame_bgr, frame_bbox, cur_session, dpr):
                    dirty = True

                if debounce_due > 0.0 and now >= debounce_due:
                    dirty = True
                    with self._lock:
                        if self._debounce_recheck_due_ts == debounce_due:
                            self._debounce_recheck_due_ts = 0.0

                ocr_cadence = (
                    self._ocr_interval_sec
                    if mode == TranslateMode.REGION
                    else max(self._ocr_interval_sec, GAME_FULLSCREEN_OCR_INTERVAL_SECONDS)
                )

                if prev_thumb is None:
                    prev_thumb = curr_thumb
                    dirty = False
                    with self._lock:
                        if self._is_session_active_locked(cur_session):
                            last_dispatch_ts = now
                            self._pending_job = _GameWorkJob(
                                session_id=self._session_id,
                                mode=self._mode,
                                region_logical=self._region_logical,
                                screen_origin_logical=self._screen_origin_logical,
                                dpr=self._dpr,
                                config=self._config,
                                force_scan=True,
                            )
                            self._worker_cond.notify_all()
                else:
                    changed_ratio = compute_changed_pixel_ratio(prev_thumb, curr_thumb)
                    mad = compute_thumbnail_mad(prev_thumb, curr_thumb)
                    prev_thumb = curr_thumb

                    # Camera pan detection: > 35% of screen moving -> defer OCR until 150ms settle
                    if changed_ratio > CAMERA_PAN_PIXEL_RATIO:
                        camera_pan_until = now + CAMERA_PAN_SETTLE_SECONDS
                        dirty = True
                    else:
                        thresh = min(GAME_MOTION_THRESHOLD, float(cfg.diff_threshold))
                        if mad >= thresh:
                            dirty = True

                    if (
                        dirty
                        and now >= camera_pan_until
                        and (now - last_dispatch_ts) >= ocr_cadence
                    ):
                        with self._lock:
                            if self._is_session_active_locked(cur_session) and not self._ocr_busy:
                                dirty = False
                                last_dispatch_ts = now
                                self._pending_job = _GameWorkJob(
                                    session_id=self._session_id,
                                    mode=self._mode,
                                    region_logical=self._region_logical,
                                    screen_origin_logical=self._screen_origin_logical,
                                    dpr=self._dpr,
                                    config=self._config,
                                    force_scan=False,
                                )
                                self._worker_cond.notify_all()

                elapsed = time.monotonic() - tick_start
                remaining = self._poll_interval_sec - elapsed
                if remaining > 0.0:
                    self._sleep_watcher(remaining)
        finally:
            try:
                self._capturer.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Thread 2: Auto-Scan OCR Worker
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    while not self._stop_event.is_set() and (
                        self._pending_job is None or self._snapshot_pinned
                    ):
                        self._worker_cond.wait(timeout=0.2)

                    if self._stop_event.is_set():
                        break

                    job = self._pending_job
                    self._pending_job = None
                    if job is None:
                        continue
                    self._ocr_busy = True

                try:
                    self._process_game_job(job)
                finally:
                    with self._lock:
                        self._ocr_busy = False
        finally:
            try:
                self._capturer.close()
            except Exception:
                pass

    def _process_game_job(self, job: _GameWorkJob) -> None:
        session_id = job.session_id
        mode = job.mode
        cfg = job.config
        dpr = job.dpr

        if not self._is_session_active(session_id):
            return

        try:
            curr_img, capture_bbox = self._capture_current_frame(
                mode=mode,
                region_logical=job.region_logical,
                screen_origin_logical=job.screen_origin_logical,
                dpr=dpr,
            )
            with self._lock:
                self._latest_frame = (curr_img, capture_bbox)
        except Exception as exc:
            logger.warning("Game OCR capture failed: %s", exc)
            self._emit_error(f"Lỗi chụp màn hình Game Mode: {exc}")
            return

        if not self._is_session_active(session_id):
            return

        try:
            ocr_lines = self._run_ocr(
                image_bgr=curr_img,
                capture_bbox=capture_bbox,
                mode=mode,
                dpr=dpr,
                cfg=cfg,
                max_width=GAME_FULLSCREEN_MAX_OCR_WIDTH,
            )
            if not self._is_session_active(session_id):
                return

            candidates = self._build_candidates_from_frame(curr_img, capture_bbox, ocr_lines, cfg)

            # Handle empty OCR carefully:
            # - solid_bg blocks clear immediately
            # - transparent_hud blocks keep alive up to 4 missed OCR ticks / 1.8s miss grace TTL!
            now_ocr = time.monotonic()
            if not candidates:
                surviving_entries: list[_ActiveEntry] = []
                with self._lock:
                    if not self._is_session_active_locked(session_id):
                        return
                    prev_entries = list(self._active_entries)
                    for entry in prev_entries:
                        if entry.block.bg_type == "transparent_hud":
                            new_streak = entry.missing_ocr_streak + 1
                            last_seen = entry.last_seen_ts if entry.last_seen_ts > 0.0 else now_ocr
                            elapsed_miss = now_ocr - last_seen
                            if new_streak < TRANSPARENT_HUD_MISSING_TICKS and elapsed_miss < TRANSPARENT_HUD_MISS_TTL_SECONDS:
                                surviving_entries.append(
                                    _ActiveEntry(
                                        block=entry.block,
                                        gray_patch=entry.gray_patch,
                                        fg_mask=entry.fg_mask,
                                        missing_ocr_streak=new_streak,
                                        last_seen_ts=last_seen,
                                    )
                                )
                    had_visible = bool(prev_entries) or not self._overlay_cleared
                    self._active_entries = surviving_entries
                    self._overlay_cleared = len(surviving_entries) == 0

                surviving_blocks = [e.block for e in surviving_entries]
                self._stabilizer.commit(surviving_blocks)
                if surviving_blocks:
                    self._emit_blocks(surviving_blocks, dpr, session_id)
                elif had_visible:
                    self._emit_clear()
                if self._is_session_active(session_id):
                    self._emit_status("active")
                return

            stabilized, needs_translation, unchanged = self._stabilizer.match_previous(candidates)
            if unchanged and not job.force_scan:
                # Refresh last_seen_ts on active transparent_hud entries when cleanly re-detected
                with self._lock:
                    for entry in self._active_entries:
                        if entry.block.bg_type == "transparent_hud":
                            entry.missing_ocr_streak = 0
                            entry.last_seen_ts = now_ocr
                if self._is_session_active(session_id):
                    self._emit_status("active")
                return

            patch_by_id: dict[int, Any] = {
                b.id: extract_bbox_gray_patch(
                    curr_img,
                    b.bbox,
                    offset_x=capture_bbox.x,
                    offset_y=capture_bbox.y,
                )
                for b in stabilized
            }
            mask_by_id: dict[int, Any] = {
                b.id: (
                    extract_foreground_mask(
                        curr_img,
                        b.bbox,
                        offset_x=capture_bbox.x,
                        offset_y=capture_bbox.y,
                    )
                    if b.bg_type == "transparent_hud"
                    else None
                )
                for b in stabilized
            }

            ready_entries = [
                _ActiveEntry(
                    block=b,
                    gray_patch=patch_by_id.get(b.id),
                    fg_mask=mask_by_id.get(b.id),
                    missing_ocr_streak=0,
                    last_seen_ts=now_ocr,
                )
                for b in stabilized
                if b.translated_text
            ]

            # Preserve transparent_hud blocks for up to 4 missed OCR ticks / 1.8s miss grace TTL
            with self._lock:
                if not self._is_session_active_locked(session_id):
                    return
                prev_entries = list(self._active_entries)
                for prev_e in prev_entries:
                    if prev_e.block.bg_type != "transparent_hud":
                        continue
                    found_in_new = False
                    for nb in stabilized:
                        ov_x = min(prev_e.block.bbox.x2, nb.bbox.x2) - max(prev_e.block.bbox.x, nb.bbox.x)
                        ov_y = min(prev_e.block.bbox.y2, nb.bbox.y2) - max(prev_e.block.bbox.y, nb.bbox.y)
                        if ov_x > 0 and ov_y > 0:
                            found_in_new = True
                            break
                    new_streak = prev_e.missing_ocr_streak + 1
                    last_seen = prev_e.last_seen_ts if prev_e.last_seen_ts > 0.0 else now_ocr
                    elapsed_miss = now_ocr - last_seen
                    if (
                        not found_in_new
                        and new_streak < TRANSPARENT_HUD_MISSING_TICKS
                        and elapsed_miss < TRANSPARENT_HUD_MISS_TTL_SECONDS
                    ):
                        ready_entries.append(
                            _ActiveEntry(
                                block=prev_e.block,
                                gray_patch=prev_e.gray_patch,
                                fg_mask=prev_e.fg_mask,
                                missing_ocr_streak=new_streak,
                                last_seen_ts=last_seen,
                            )
                        )

                had_prev_entries = bool(prev_entries) or not self._overlay_cleared
                self._active_entries = list(ready_entries)
                ready_blocks = [e.block for e in ready_entries]
                self._overlay_cleared = len(ready_blocks) == 0

            self._stabilizer.commit(ready_blocks)

            if ready_blocks:
                self._emit_blocks(ready_blocks, dpr, session_id)
            elif had_prev_entries:
                self._emit_clear()

            if not needs_translation:
                if self._is_session_active(session_id):
                    self._emit_status("active")
                return

            # Quota protection: In-flight dedup (TTL-safe) + ~220ms/2-tick debounce
            now = time.monotonic()
            lang_val = SourceLang.from_value(cfg.source_lang).value
            with self._lock:
                if not self._is_session_active_locked(session_id):
                    return
                not_in_flight = [
                    b for b in needs_translation
                    if not self._is_in_flight_locked(cfg.source_lang, b.original_text, now)
                ]
                if not not_in_flight:
                    return

                ready_to_send, _waiting = self._filter_debounced_blocks_locked(
                    not_in_flight,
                    cfg.source_lang,
                    now,
                )
                if not ready_to_send:
                    return

                self._ensure_executors_locked()
                executor = self._translate_executor
                if executor is None:
                    return

                in_flight_keys: list[tuple[str, str]] = []
                for b in ready_to_send:
                    norm = _normalize_hud_text(b.original_text)
                    if norm:
                        k = (lang_val, norm)
                        self._in_flight_texts[k] = now
                        in_flight_keys.append(k)

            # Prioritize chunks near cursor + paragraphs and split into chunks of 6-8 blocks
            cursor_pos = _get_cursor_physical_pos()
            chunks = _prioritize_and_chunk_blocks(ready_to_send, cursor_pos, chunk_size=self._chunk_size)

            self._emit_status("busy")
            try:
                executor.submit(
                    self._run_chunked_translation_task,
                    session_id,
                    mode,
                    dpr,
                    cfg,
                    chunks,
                    {b.id: patch_by_id.get(b.id) for b in ready_to_send},
                    {b.id: mask_by_id.get(b.id) for b in ready_to_send},
                    in_flight_keys,
                )
            except RuntimeError:
                with self._lock:
                    for k in in_flight_keys:
                        self._in_flight_texts.pop(k, None)
        except Exception as exc:
            logger.warning("Game OCR processing error: %s", exc)
            self._emit_error(f"Lỗi xử lý Game Mode: {exc}")
            if self._is_session_active(session_id):
                self._emit_status("active")

    # ------------------------------------------------------------------
    # Stage 3: Fast Chunked Translation + Non-Silent 2.5s Fallback
    # ------------------------------------------------------------------

    def _pace_network_request(self, cfg: AppConfig, mode: TranslateMode, used_google_fast: bool) -> None:
        if cfg.is_local_effective() and not used_google_fast:
            return
        if used_google_fast:
            min_interval = GAME_FAST_GOOGLE_MIN_INTERVAL
        elif cfg.effective_provider() == "free_fallback":
            min_interval = GAME_FREE_FALLBACK_MIN_INTERVAL
        elif mode == TranslateMode.REGION:
            min_interval = REGION_MIN_CLOUD_INTERVAL_SECONDS
        else:
            min_interval = MIN_CLOUD_INTERVAL_SECONDS

        if min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_cloud_request_ts
            wait_sec = max(0.0, min_interval - elapsed) if self._last_cloud_request_ts > 0.0 else 0.0
        if wait_sec > 0.0:
            time.sleep(min(wait_sec, 0.8))
        with self._lock:
            self._last_cloud_request_ts = time.monotonic()

    def _translate_single_chunk(
        self,
        chunk: list[GameHUDBlock],
        cfg: AppConfig,
        mode: TranslateMode,
    ) -> dict[int, str]:
        """Translate one 6-8 block chunk via Fast Google Batch or LLM with hard 2.5s auto-fallback."""
        text_blocks = [
            TextBlock(
                id=b.id,
                text=b.original_text,
                bbox=b.bbox,
                bg_color=b.bg_color,
                fg_color=b.fg_color,
                line_count=b.line_count,
            )
            for b in chunk
        ]

        # External/injected translator (e.g., unit test mock) -> invoke directly with safe error catch
        if not self._owns_translator:
            translated_list = self._translator.translate_blocks(text_blocks, cfg.source_lang)
            return {
                tb.id: " ".join(str(tb.translated_text or "").split())
                for tb in translated_list
                if tb.translated_text and str(tb.translated_text).strip()
            }

        with self._lock:
            fast_mode = self._fast_game_translate
            guard_exec = self._llm_guard_executor

        # Fast Game Translation Mode (default ON when not using Ollama Local):
        # Uses Google Translate batch ([[[LUMEN_SPLIT]]], ~300ms/chunk) + full RAM/SQLite cache
        if fast_mode and not cfg.use_local_mode:
            self._pace_network_request(cfg, mode, used_google_fast=True)
            res = self._translator._translate_via_free_fallback(text_blocks, cfg.source_lang)
            if res:
                self._translator._record_request("Game Fast Batch (Google)")
            return {k: " ".join(str(v).split()) for k, v in res.items() if v and str(v).strip()}

        # Cloud AI / Ollama Local path with hard 2.5s timeout + immediate non-silent fallback
        self._pace_network_request(cfg, mode, used_google_fast=False)
        results: dict[int, str] = {}
        llm_failed = False

        try:
            if guard_exec is not None:
                fut = guard_exec.submit(self._translator.translate_blocks, text_blocks, cfg.source_lang)
                translated_list = fut.result(timeout=self._llm_timeout_sec)
            else:
                translated_list = self._translator.translate_blocks(text_blocks, cfg.source_lang)

            for tb in translated_list:
                cleaned = " ".join(str(tb.translated_text or "").split())
                if cleaned and cleaned != tb.original_text.strip():
                    results[tb.id] = cleaned
        except FutureTimeoutError:
            logger.warning(
                "Game Mode LLM chunk exceeded %.1fs timeout — falling back immediately to Google Translate batch.",
                self._llm_timeout_sec,
            )
            llm_failed = True
        except Exception as exc:
            logger.warning(
                "Game Mode LLM chunk failed (%s) — falling back immediately to Google Translate batch.",
                exc,
            )
            llm_failed = True

        missing = [tb for tb in text_blocks if tb.id not in results]
        if missing and (llm_failed or len(missing) > 0):
            try:
                fb = self._translator._translate_via_free_fallback(missing, cfg.source_lang)
                for k, v in fb.items():
                    cleaned = " ".join(str(v or "").split())
                    if cleaned:
                        results[k] = cleaned
                if fb:
                    self._translator._record_request("Game Auto-Fallback (Google)")
            except Exception as fb_exc:
                logger.warning("Game Mode auto-fallback failed: %s", fb_exc)

        return results

    def _run_chunked_translation_task(
        self,
        session_id: int,
        mode: TranslateMode,
        dpr: float,
        cfg: AppConfig,
        chunks: list[list[GameHUDBlock]],
        capture_patches: dict[int, Any],
        capture_masks: dict[int, Any],
        in_flight_keys: list[tuple[str, str]],
    ) -> None:
        """Translate chunks progressively, persisting every result to RAM+SQLite and NEVER leaking in-flight keys."""
        lang_val = SourceLang.from_value(cfg.source_lang).value
        try:
            for chunk in chunks:
                if not self._is_session_active(session_id):
                    return

                try:
                    by_id = self._translate_single_chunk(chunk, cfg, mode)
                except Exception as chunk_exc:
                    logger.warning("Game Mode chunk translation error: %s", chunk_exc)
                    by_id = {}

                # ALWAYS persist valid translations into RAM + SQLite cache (0 wasted tokens!)
                for blk in chunk:
                    tr_text = by_id.get(blk.id, "")
                    if tr_text:
                        blk.translated_text = tr_text
                        self._hud_cache.set(cfg.source_lang, blk.original_text, tr_text)
                        if self._cache is not None:
                            self._cache.set(cfg.source_lang, "game_ui", blk.original_text, tr_text)
                    # Release completed chunk keys from in-flight immediately
                    norm = _normalize_hud_text(blk.original_text)
                    if norm:
                        with self._lock:
                            self._in_flight_texts.pop((lang_val, norm), None)

                if not self._is_session_active(session_id):
                    return

                # Per-block post-API validation:
                # - transparent_hud: NEVER drop due to 3D RGB MAD!
                # - solid_bg: relaxed MAD threshold so hover highlights/glows on Journal don't drop results!
                with self._lock:
                    latest_frame = self._latest_frame

                relaxed_solid_mad = max(24.0, self._block_change_mad_threshold * POST_API_SOLID_MAD_MULTIPLIER)
                fresh_entries: list[_ActiveEntry] = []
                for blk in chunk:
                    if not blk.translated_text:
                        continue
                    cap_patch = capture_patches.get(blk.id)
                    cap_mask = capture_masks.get(blk.id)
                    if blk.bg_type == "solid_bg" and latest_frame is not None and cap_patch is not None:
                        live_img, live_bbox = latest_frame
                        live_patch = extract_bbox_gray_patch(
                            live_img,
                            blk.bbox,
                            offset_x=live_bbox.x,
                            offset_y=live_bbox.y,
                        )
                        if compute_patch_mad(cap_patch, live_patch) >= relaxed_solid_mad:
                            continue
                    fresh_entries.append(
                        _ActiveEntry(
                            block=blk,
                            gray_patch=cap_patch,
                            fg_mask=cap_mask,
                            missing_ocr_streak=0,
                            last_seen_ts=time.monotonic(),
                        )
                    )

                if not fresh_entries:
                    continue

                with self._lock:
                    if not self._is_session_active_locked(session_id):
                        return
                    merged_entries: list[_ActiveEntry] = []
                    for ex in self._active_entries:
                        replaced = False
                        for new_e in fresh_entries:
                            ov_x = min(ex.block.bbox.x2, new_e.block.bbox.x2) - max(ex.block.bbox.x, new_e.block.bbox.x)
                            ov_y = min(ex.block.bbox.y2, new_e.block.bbox.y2) - max(ex.block.bbox.y, new_e.block.bbox.y)
                            if ov_x > 0 and ov_y > 0:
                                replaced = True
                                break
                        if not replaced:
                            merged_entries.append(ex)
                    merged_entries.extend(fresh_entries)
                    self._active_entries = merged_entries
                    final_blocks = [e.block for e in merged_entries]

                self._stabilizer.commit(final_blocks)

                if self._emit_blocks(final_blocks, dpr, session_id):
                    self._emit_stats()

            if self._is_session_active(session_id):
                self._emit_status("active")
        except Exception as exc:
            logger.warning("Game Mode translation error: %s", exc)
            self._emit_error(f"Lỗi dịch Game Mode: {exc}")
            if self._is_session_active(session_id):
                self._emit_status("active")
        finally:
            # GUARANTEED cleanup: no text can EVER remain stuck in _in_flight_texts!
            with self._lock:
                for k in in_flight_keys:
                    self._in_flight_texts.pop(k, None)

    # ------------------------------------------------------------------
    # Stage 4: On-Demand Snapshot Worker (Alt + Q)
    # ------------------------------------------------------------------

    def _run_snapshot_worker(
        self,
        snap_id: int,
        dpr: float,
        region_logical: tuple[int, int, int, int] | None,
        screen_origin_logical: tuple[int, int],
        cfg: AppConfig,
    ) -> None:
        """Capture 1 static high-res frame, OCR everything, translate progressively, and pin."""
        try:
            if not self._is_snapshot_active(snap_id):
                return

            mode = TranslateMode.REGION if region_logical is not None else TranslateMode.FULLSCREEN
            curr_img, capture_bbox = self._capture_current_frame(
                mode=mode,
                region_logical=region_logical,
                screen_origin_logical=screen_origin_logical,
                dpr=dpr,
            )
            if not self._is_snapshot_active(snap_id):
                return

            ocr_lines = self._run_ocr(
                image_bgr=curr_img,
                capture_bbox=capture_bbox,
                mode=mode,
                dpr=dpr,
                cfg=cfg,
                max_width=GAME_SNAPSHOT_MAX_OCR_WIDTH,
            )
            if not self._is_snapshot_active(snap_id):
                return

            candidates = self._build_candidates_from_frame(curr_img, capture_bbox, ocr_lines, cfg)
            if not candidates:
                self._emit_clear()
                self._emit_status("active")
                return

            ready_blocks = [b for b in candidates if b.translated_text]
            uncached = [b for b in candidates if not b.translated_text]

            if ready_blocks:
                self._emit_blocks(ready_blocks, dpr, -1, is_snapshot=True, snap_id=snap_id)

            if not uncached:
                self._emit_status("active")
                return

            cursor_pos = _get_cursor_physical_pos()
            chunks = _prioritize_and_chunk_blocks(uncached, cursor_pos, chunk_size=self._chunk_size)

            accumulated = list(ready_blocks)
            for chunk in chunks:
                if not self._is_snapshot_active(snap_id):
                    return
                try:
                    by_id = self._translate_single_chunk(chunk, cfg, mode)
                except Exception as exc:
                    logger.warning("Snapshot chunk translation failed: %s", exc)
                    by_id = {}

                for blk in chunk:
                    tr = by_id.get(blk.id, "")
                    if tr:
                        blk.translated_text = tr
                        self._hud_cache.set(cfg.source_lang, blk.original_text, tr)
                        if self._cache is not None:
                            self._cache.set(cfg.source_lang, "game_ui", blk.original_text, tr)
                        accumulated.append(blk)

                if not self._is_snapshot_active(snap_id):
                    return
                if accumulated:
                    self._emit_blocks(list(accumulated), dpr, -1, is_snapshot=True, snap_id=snap_id)
                    self._emit_stats()

            if self._is_snapshot_active(snap_id):
                self._emit_status("active")
        except Exception as exc:
            logger.warning("Game Mode snapshot failed: %s", exc)
            self._emit_error(f"Lỗi chụp dịch tức thì (Alt+Q): {exc}")
            if self._is_snapshot_active(snap_id):
                self._emit_status("active")
