from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
import difflib
import logging
import threading
import time
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

from cache_manager import CacheManager
from capture import ScreenCapturer, compute_thumbnail_gray, compute_thumbnail_mad
from color_sampler import enrich_blocks_with_colors
from models import AppConfig, BBox, TextBlock, TranslateMode, TranslatedBlock
from ocr_engine import DEFAULT_MIN_CONFIDENCE, OCREngine, filter_ocr_lines
from text_merger import merge_ocr_lines
from translator import (
    MIN_CLOUD_INTERVAL_SECONDS,
    REGION_MIN_CLOUD_INTERVAL_SECONDS,
    SmartTranslator,
)

logger = logging.getLogger(__name__)

MOTION_POLL_INTERVAL_SECONDS = 0.04
DEFAULT_MOTION_THRESHOLD = 2.8
SETTLE_DELAY_SECONDS = 0.22
REGION_OCR_INTERVAL_SECONDS = 0.16
REGION_FAST_OCR_INTERVAL_SECONDS = 0.075
REGION_FAST_CLOUD_INTERVAL_SECONDS = 0.12
REGION_CLOUD_SLOW_FALLBACK_SECONDS = 2.4
REGION_CLEAR_SIMILARITY_THRESHOLD = 0.65
REGION_KEEP_SIMILARITY_THRESHOLD = 0.85
SHUTDOWN_JOIN_TIMEOUT_SECONDS = 0.35
TEXT_SIMILARITY_DEDUP_THRESHOLD = 0.90
CLOUD_MIN_REQUEST_INTERVAL_SECONDS = MIN_CLOUD_INTERVAL_SECONDS
REGION_CLOUD_MIN_REQUEST_INTERVAL_SECONDS = REGION_MIN_CLOUD_INTERVAL_SECONDS


def normalize_ocr_blocks_signature(blocks: list[TextBlock]) -> str:
    """Build a normalized canonical text signature from merged OCR blocks for deduplication."""
    parts = [
        " ".join(str(b.text or "").strip().lower().split())
        for b in blocks
        if b.text and str(b.text).strip()
    ]
    return "\n".join(parts)


def compute_text_similarity(prev_sig: str, curr_sig: str) -> float:
    """Compute similarity ratio [0.0, 1.0] between two normalized OCR text signatures."""
    if not prev_sig and not curr_sig:
        return 1.0
    if not prev_sig or not curr_sig:
        return 0.0
    if prev_sig == curr_sig:
        return 1.0
    return float(difflib.SequenceMatcher(None, prev_sig, curr_sig).ratio())


@dataclass(frozen=True)
class _WorkJob:
    generation: int
    session_id: int
    mode: TranslateMode
    region_logical: tuple[int, int, int, int] | None
    screen_origin_logical: tuple[int, int]
    dpr: float
    config: AppConfig
    force_scan: bool = False


class TranslationPipeline(QObject):
    """Non-blocking 3-stage real-time translation pipeline.

    Thread 1 (Motion Watcher):
        Polls 160x90 grayscale frame diffs every 70ms, never blocked by OCR or HTTP.
        - FULLSCREEN: motion (MAD >= 2.8) immediately increments generation_id and emits
          ``clear_requested`` (<70ms). Once stationary for 220ms, dispatches OCR once.
        - REGION: avoids blanking overlays on raw pixel motion; dispatches fast OCR (~250ms)
          whenever region pixels change so subtitles on moving video never flicker.

    Thread 2 (OCR Worker):
        Captures full-res frame, runs OCR + filtering + paragraph merging (~50-100ms),
        NEVER blocks on HTTP requests.
        - REGION instant clear: right after OCR (before AI call), if ``len(blocks) == 0``
          or similarity vs displayed overlay text < 0.65, immediately bumps ``generation_id``
          and emits ``clear_requested``. Keeps overlay only when similarity >= 0.85.
        - Emits cached blocks immediately and submits uncached blocks to the Translation Executor.

    Stage 3 (Translation Executor — ThreadPoolExecutor(max_workers=2)):
        Runs Cloud/Local translation asynchronously without blocking Motion Watcher or OCR.
        Enforces 4 mandatory ``generation_id`` gates (a, b, c, d) across BOTH REGION and
        FULLSCREEN modes so late responses from superseded text are always discarded.
    """

    blocks_ready = pyqtSignal(list, float)
    clear_requested = pyqtSignal()
    status_changed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    stats_updated = pyqtSignal(str, int)  # (active_source_label, requests_today)

    def __init__(
        self,
        config: AppConfig,
        capturer: ScreenCapturer | None = None,
        ocr_engine: OCREngine | None = None,
        translator: SmartTranslator | None = None,
        cache: CacheManager | None = None,
        text_similarity_threshold: float = TEXT_SIMILARITY_DEDUP_THRESHOLD,
        cloud_min_interval_sec: float | None = None,
        motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
        motion_poll_interval_sec: float = MOTION_POLL_INTERVAL_SECONDS,
        settle_delay_sec: float = SETTLE_DELAY_SECONDS,
        region_ocr_interval_sec: float = REGION_FAST_OCR_INTERVAL_SECONDS,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._config: AppConfig = AppConfig.from_dict(config.to_dict())
        self._capturer: ScreenCapturer = capturer if capturer is not None else ScreenCapturer()
        self._ocr: OCREngine = ocr_engine if ocr_engine is not None else OCREngine()
        self._text_similarity_threshold: float = float(text_similarity_threshold)
        self._motion_threshold: float = max(0.1, float(motion_threshold))
        self._motion_poll_interval_sec: float = max(0.01, float(motion_poll_interval_sec))
        self._settle_delay_sec: float = max(0.05, float(settle_delay_sec))
        self._region_ocr_interval_sec: float = max(0.04, float(region_ocr_interval_sec))

        if translator is not None:
            self._translator: SmartTranslator = translator
            self._cache: CacheManager | None = cache if cache is not None else getattr(translator, "cache", None)
        else:
            self._cache = cache if cache is not None else CacheManager()
            self._translator = SmartTranslator(self._config, cache=self._cache)

        if cloud_min_interval_sec is not None:
            self._cloud_min_interval_sec: float = max(0.0, float(cloud_min_interval_sec))
            self._region_cloud_min_interval_sec: float = max(0.0, float(cloud_min_interval_sec))
        else:
            tr_interval = getattr(self._translator, "min_cloud_interval", None)
            if isinstance(tr_interval, (int, float)):
                self._cloud_min_interval_sec = max(0.0, float(tr_interval))
            else:
                self._cloud_min_interval_sec = CLOUD_MIN_REQUEST_INTERVAL_SECONDS

            # Faster Region pacing (~0.12s) for snappy movie dialogue transitions while keeping cache & 429 pool intact
            self._region_cloud_min_interval_sec = REGION_FAST_CLOUD_INTERVAL_SECONDS

        self._lock = threading.Lock()
        self._watcher_cond = threading.Condition(self._lock)
        self._worker_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._watcher_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._translate_executor: ThreadPoolExecutor | None = None
        self._slow_guard_executor: ThreadPoolExecutor | None = None

        self._mode: TranslateMode = TranslateMode.IDLE
        self._last_active_mode: TranslateMode = TranslateMode.IDLE
        self._paused: bool = False
        self._region_logical: tuple[int, int, int, int] | None = None
        self._screen_origin_logical: tuple[int, int] = (0, 0)
        self._dpr: float = 1.0

        # Synchronization & anti-stale state (protected by self._lock)
        self._generation: int = 0
        self._session_id: int = 0
        self._last_emitted_gen: int = -1
        self._last_motion_ts: float = 0.0
        self._settled_dispatched: bool = False
        self._overlay_cleared: bool = True
        self._force_scan: bool = False
        self._pending_job: _WorkJob | None = None
        self._ocr_busy: bool = False
        self._last_emitted_status: str = "idle"

        # Text-tracking state shared across OCR Worker and Translation Executor
        self._displayed_ocr_sig: str = ""
        self._last_ocr_text_sig: str = ""
        self._last_translated_blocks: list[TranslatedBlock] = []
        self._in_flight_ocr_sig: str = ""
        self._in_flight_gen: int = -1
        self._last_cloud_request_ts: float = 0.0

    # ------------------------------------------------------------------
    # Properties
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
    def is_active(self) -> bool:
        with self._lock:
            return (
                not self._stop_event.is_set()
                and self._mode != TranslateMode.IDLE
                and not self._paused
            )

    @property
    def active_region_logical(self) -> tuple[int, int, int, int] | None:
        with self._lock:
            return self._region_logical

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def bump_generation(self) -> int:
        """Thread-safely increment generation_id, invalidating any in-flight worker/translation job."""
        with self._lock:
            self._generation += 1
            self._pending_job = None
            self._in_flight_ocr_sig = ""
            self._in_flight_gen = -1
            new_gen = self._generation
            self._worker_cond.notify_all()
            return new_gen

    def is_output_current(self) -> bool:
        """Return True when the most recently emitted blocks still match the live generation."""
        with self._lock:
            return (
                not self._stop_event.is_set()
                and self._mode != TranslateMode.IDLE
                and not self._paused
                and self._last_emitted_gen == self._generation
            )

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    @staticmethod
    def logical_to_physical_bbox(
        region_logical: tuple[int, int, int, int],
        dpr: float,
        screen_origin_logical: tuple[int, int],
        monitor_bbox: BBox,
    ) -> BBox:
        """Convert a logical screen rect into a clamped physical BBox on the monitor."""
        rx, ry, rw, rh = (
            int(region_logical[0]),
            int(region_logical[1]),
            max(1, int(region_logical[2])),
            max(1, int(region_logical[3])),
        )
        ox_l, oy_l = int(screen_origin_logical[0]), int(screen_origin_logical[1])
        scale = float(dpr) if dpr and dpr > 0 else 1.0

        px = monitor_bbox.x + int(round((rx - ox_l) * scale))
        py = monitor_bbox.y + int(round((ry - oy_l) * scale))
        pw = max(1, int(round(rw * scale)))
        ph = max(1, int(round(rh * scale)))

        # Clamp strictly within primary monitor bounds so capture_region offset stays exact.
        x1 = max(monitor_bbox.x, min(px, monitor_bbox.x2 - 1))
        y1 = max(monitor_bbox.y, min(py, monitor_bbox.y2 - 1))
        x2 = max(x1 + 1, min(px + pw, monitor_bbox.x2))
        y2 = max(y1 + 1, min(py + ph, monitor_bbox.y2))
        return BBox(x=x1, y=y1, w=max(1, x2 - x1), h=max(1, y2 - y1))

    # ------------------------------------------------------------------
    # Public Control API
    # ------------------------------------------------------------------

    def _reset_session_text_state_locked(self) -> None:
        self._displayed_ocr_sig = ""
        self._last_ocr_text_sig = ""
        self._last_translated_blocks = []
        self._in_flight_ocr_sig = ""
        self._in_flight_gen = -1
        self._overlay_cleared = True

    def start_fullscreen(self, dpr: float = 1.0) -> None:
        """Start continuous real-time translation across the entire primary monitor."""
        if self._stop_event.is_set():
            return
        scale = float(dpr) if dpr and dpr > 0 else 1.0
        with self._lock:
            self._dpr = scale
            self._mode = TranslateMode.FULLSCREEN
            self._last_active_mode = TranslateMode.FULLSCREEN
            self._region_logical = None
            self._paused = False
            self._generation += 1
            self._session_id += 1
            self._last_motion_ts = 0.0
            self._settled_dispatched = False
            self._pending_job = None
            self._force_scan = True
            self._reset_session_text_state_locked()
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
        """Start continuous real-time translation inside a user-selected logical screen rect."""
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
        with self._lock:
            self._dpr = scale
            self._mode = TranslateMode.REGION
            self._last_active_mode = TranslateMode.REGION
            self._region_logical = (rx, ry, rw, rh)
            self._screen_origin_logical = origin
            self._paused = False
            self._generation += 1
            self._session_id += 1
            self._last_motion_ts = 0.0
            self._settled_dispatched = False
            self._pending_job = None
            self._force_scan = True
            self._reset_session_text_state_locked()
            self._ensure_threads_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()
        self._emit_status("active")

    def pause(self) -> None:
        """Pause scanning immediately and invalidate any in-flight OCR/translation work."""
        with self._lock:
            if self._mode != TranslateMode.IDLE:
                self._last_active_mode = self._mode
            self._paused = True
            self._generation += 1
            self._pending_job = None
            self._force_scan = False
            self._settled_dispatched = False
            self._reset_session_text_state_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()
        self._emit_status("paused")

    def resume(self, dpr: float | None = None) -> TranslateMode:
        """Resume the previous REGION/FULLSCREEN mode (defaulting to FULLSCREEN if never started)."""
        if self._stop_event.is_set():
            return TranslateMode.IDLE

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
            self._generation += 1
            self._session_id += 1
            self._last_motion_ts = 0.0
            self._settled_dispatched = False
            self._pending_job = None
            self._force_scan = True
            self._reset_session_text_state_locked()
            resumed_mode = self._mode
            self._ensure_threads_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()

        self._emit_status("active")
        return resumed_mode

    def stop_to_idle(self) -> None:
        """Stop active scanning and return pipeline to idle state."""
        with self._lock:
            self._mode = TranslateMode.IDLE
            self._paused = False
            self._generation += 1
            self._pending_job = None
            self._force_scan = False
            self._settled_dispatched = False
            self._reset_session_text_state_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()
        self._emit_status("idle")

    def update_config(self, config: AppConfig) -> None:
        """Apply updated AppConfig and force a fresh re-scan if translation parameters changed."""
        new_cfg = AppConfig.from_dict(config.to_dict())
        with self._lock:
            prev = self._config
            self._config = new_cfg
            translation_changed = (
                prev.source_lang != new_cfg.source_lang
                or prev.style_preset != new_cfg.style_preset
                or prev.provider != new_cfg.provider
                or prev.model_name != new_cfg.model_name
                or prev.api_key != new_cfg.api_key
                or prev.api_base_url != new_cfg.api_base_url
                or prev.use_local_mode != new_cfg.use_local_mode
                or prev.local_ollama_url != new_cfg.local_ollama_url
                or prev.local_ollama_model != new_cfg.local_ollama_model
            )
            active_now = self._mode != TranslateMode.IDLE and not self._paused
            if translation_changed and active_now:
                self._generation += 1
                self._session_id += 1
                self._pending_job = None
                self._settled_dispatched = False
                self._force_scan = True
                self._reset_session_text_state_locked()
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()

        self._translator.update_config(new_cfg)
        self._emit_stats()

    def get_runtime_stats(self) -> dict[str, Any]:
        """Return active translation source label and daily request count."""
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
        label = (
            f"Ollama Local ({cfg.local_ollama_model})"
            if cfg.use_local_mode
            else cfg.effective_provider()
        )
        return {
            "source_label": label,
            "requests_today": 0,
            "active_cooldowns": 0,
            "pool_size": len(cfg.get_api_keys()),
            "is_local": cfg.is_local_effective(),
        }

    def test_connection(self, config: AppConfig) -> tuple[bool, str]:
        """Test connectivity for the supplied AppConfig via SmartTranslator."""
        return self._translator.test_connection(config)

    def shutdown(self) -> None:
        """Stop background threads and executor quickly (<0.4s) and release resources."""
        self._stop_event.set()
        with self._lock:
            self._mode = TranslateMode.IDLE
            self._paused = False
            self._generation += 1
            self._pending_job = None
            self._force_scan = False
            self._settled_dispatched = False
            self._reset_session_text_state_locked()
            watcher = self._watcher_thread
            worker = self._worker_thread
            executor = self._translate_executor
            guard_executor = self._slow_guard_executor
            self._translate_executor = None
            self._slow_guard_executor = None
            self._watcher_cond.notify_all()
            self._worker_cond.notify_all()

        for ex in (executor, guard_executor):
            if ex is not None:
                try:
                    ex.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass

        current = threading.current_thread()
        deadline = time.monotonic() + SHUTDOWN_JOIN_TIMEOUT_SECONDS
        for thread in (watcher, worker):
            if thread is not None and thread.is_alive() and thread is not current:
                remaining = max(0.01, deadline - time.monotonic())
                thread.join(timeout=remaining)

        try:
            self._capturer.close()
        except Exception:
            pass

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
    # Thread Management & Signal Helpers
    # ------------------------------------------------------------------

    def _ensure_threads_locked(self) -> None:
        if self._translate_executor is None:
            self._translate_executor = ThreadPoolExecutor(
                max_workers=4,
                thread_name_prefix="lumentrans-translate",
            )
        if self._slow_guard_executor is None:
            self._slow_guard_executor = ThreadPoolExecutor(
                max_workers=4,
                thread_name_prefix="lumentrans-cloud-guard",
            )
        if self._watcher_thread is None or not self._watcher_thread.is_alive():
            self._watcher_thread = threading.Thread(
                target=self._motion_watcher_loop,
                name="lumentrans-motion-watcher",
                daemon=True,
            )
            self._watcher_thread.start()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="lumentrans-ocr-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def _dispatch_job_locked(self, job: _WorkJob) -> None:
        self._pending_job = job
        self._worker_cond.notify_all()

    def _is_generation_active_locked(self, gen: int) -> bool:
        return (
            not self._stop_event.is_set()
            and self._generation == gen
            and not self._paused
            and self._mode != TranslateMode.IDLE
        )

    def _is_generation_active(self, gen: int) -> bool:
        if self._stop_event.is_set():
            return False
        with self._lock:
            return self._is_generation_active_locked(gen)

    def _sleep_watcher(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        deadline = time.monotonic() + seconds
        with self._lock:
            while not self._stop_event.is_set():
                if self._force_scan or self._paused or self._mode == TranslateMode.IDLE:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return
                self._watcher_cond.wait(timeout=remaining)

    def _wait_interruptible(self, seconds: float, expected_gen: int) -> bool:
        """Sleep up to ``seconds``, waking immediately if stopped or generation changes."""
        if seconds <= 0.0:
            return self._is_generation_active(expected_gen)
        deadline = time.monotonic() + seconds
        with self._lock:
            while True:
                if not self._is_generation_active_locked(expected_gen):
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return True
                self._worker_cond.wait(timeout=remaining)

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
        blocks: list[TranslatedBlock],
        dpr: float,
        expected_gen: int,
        *,
        session_id: int | None = None,
        displayed_sig: str | None = None,
        save_last: bool = False,
    ) -> bool:
        with self._lock:
            if not self._is_generation_active_locked(expected_gen):
                return False
            if session_id is not None and self._session_id != session_id:
                return False
            self._last_emitted_gen = expected_gen
            self._overlay_cleared = len(blocks) == 0
            if displayed_sig is not None:
                self._displayed_ocr_sig = displayed_sig
            if save_last and displayed_sig is not None:
                self._last_ocr_text_sig = displayed_sig
                self._last_translated_blocks = list(blocks)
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

    def _translator_needs_network(self, blocks: list[TextBlock], cfg: AppConfig) -> bool:
        check_fn = getattr(self._translator, "has_uncached_blocks", None)
        if callable(check_fn):
            try:
                res = check_fn(blocks, cfg.source_lang)
                if isinstance(res, bool):
                    return res
            except Exception:
                pass
        return True

    def _split_cached_blocks(
        self,
        blocks: list[TextBlock],
        cfg: AppConfig,
    ) -> tuple[dict[int, TranslatedBlock], list[TextBlock]]:
        """Partition color-enriched blocks into cached TranslatedBlocks and uncached TextBlocks."""
        if not blocks:
            return ({}, [])
        if isinstance(self._translator, SmartTranslator):
            return self._translator.split_cached_blocks(blocks, cfg.source_lang)
        if self._cache is None:
            return ({}, list(blocks))

        cached_map: dict[int, TranslatedBlock] = {}
        uncached: list[TextBlock] = []
        for block in blocks:
            text = str(block.text or "").strip()
            if not text:
                continue
            hit = self._cache.get(cfg.source_lang, cfg.style_preset, block.text)
            if hit is not None:
                cached_map[block.id] = TranslatedBlock(
                    id=block.id,
                    original_text=block.text,
                    translated_text=hit,
                    bbox=block.bbox,
                    bg_color=block.bg_color,
                    fg_color=block.fg_color,
                    line_count=block.line_count,
                )
            else:
                uncached.append(block)
        return (cached_map, uncached)

    def _capture_current_frame(
        self,
        mode: TranslateMode,
        region_logical: tuple[int, int, int, int] | None,
        screen_origin_logical: tuple[int, int],
        dpr: float,
    ) -> tuple[Any, BBox]:
        if mode == TranslateMode.REGION and region_logical is not None:
            mon_bbox = self._capturer.get_primary_monitor_bbox()
            capture_bbox = self.logical_to_physical_bbox(
                region_logical=region_logical,
                dpr=dpr,
                screen_origin_logical=screen_origin_logical,
                monitor_bbox=mon_bbox,
            )
            img = self._capturer.capture_region(capture_bbox)
            return (img, capture_bbox)
        return self._capturer.capture_fullscreen()

    def _run_ocr_and_filter(
        self,
        image_bgr: Any,
        capture_bbox: BBox,
        mode: TranslateMode,
        dpr: float,
        cfg: AppConfig,
    ) -> list[Any]:
        is_fullscreen = mode == TranslateMode.FULLSCREEN
        if isinstance(self._ocr, OCREngine):
            return self._ocr.recognize(
                image_bgr,
                cfg.source_lang,
                offset_x=capture_bbox.x,
                offset_y=capture_bbox.y,
                min_confidence=DEFAULT_MIN_CONFIDENCE,
                is_fullscreen=is_fullscreen,
                dpr=dpr,
                filter_noise=True,
            )

        # Compatibility path for custom/mock OCR engines accepting (img, lang, offset_x, offset_y).
        raw_lines = self._ocr.recognize(
            image_bgr,
            cfg.source_lang,
            offset_x=capture_bbox.x,
            offset_y=capture_bbox.y,
        )
        return filter_ocr_lines(
            raw_lines,
            min_confidence=DEFAULT_MIN_CONFIDENCE,
            dpr=dpr,
            is_fullscreen=is_fullscreen,
            screen_bbox=capture_bbox,
        )

    # ------------------------------------------------------------------
    # Thread 1: Motion Watcher (70ms non-blocking loop)
    # ------------------------------------------------------------------

    def _motion_watcher_loop(self) -> None:
        prev_thumb: Any = None
        last_session_id: int = -1
        last_region_dispatch_ts: float = 0.0
        region_dirty: bool = False

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    while not self._stop_event.is_set() and (
                        self._mode == TranslateMode.IDLE or self._paused
                    ):
                        prev_thumb = None
                        region_dirty = False
                        self._watcher_cond.wait(timeout=0.2)

                    if self._stop_event.is_set():
                        break

                    cur_gen = self._generation
                    cur_session = self._session_id
                    mode = self._mode
                    region_logical = self._region_logical
                    screen_origin_logical = self._screen_origin_logical
                    dpr = self._dpr
                    cfg = self._config
                    force_scan = self._force_scan
                    if force_scan:
                        self._force_scan = False

                if force_scan or cur_session != last_session_id:
                    prev_thumb = None
                    region_dirty = False
                    last_session_id = cur_session

                tick_start = time.monotonic()

                try:
                    frame_bgr, _bbox = self._capture_current_frame(
                        mode=mode,
                        region_logical=region_logical,
                        screen_origin_logical=screen_origin_logical,
                        dpr=dpr,
                    )
                    curr_thumb = compute_thumbnail_gray(frame_bgr)
                except Exception as exc:
                    logger.warning("Motion watcher capture failed: %s", exc)
                    self._emit_error(f"Lỗi chụp màn hình: {exc}")
                    self._sleep_watcher(self._motion_poll_interval_sec)
                    continue

                now = time.monotonic()

                if prev_thumb is None:
                    # First frame after start/resume/config-change: establish baseline & dispatch once.
                    prev_thumb = curr_thumb
                    region_dirty = False
                    with self._lock:
                        if (
                            self._stop_event.is_set()
                            or self._paused
                            or self._mode == TranslateMode.IDLE
                            or self._generation != cur_gen
                        ):
                            continue
                        self._last_motion_ts = now - self._settle_delay_sec
                        self._settled_dispatched = True
                        last_region_dispatch_ts = now
                        self._dispatch_job_locked(
                            _WorkJob(
                                generation=self._generation,
                                session_id=self._session_id,
                                mode=self._mode,
                                region_logical=self._region_logical,
                                screen_origin_logical=self._screen_origin_logical,
                                dpr=self._dpr,
                                config=self._config,
                                force_scan=True,
                            )
                        )
                else:
                    mad = compute_thumbnail_mad(prev_thumb, curr_thumb)
                    prev_thumb = curr_thumb

                    if mode == TranslateMode.FULLSCREEN:
                        if mad >= self._motion_threshold:
                            should_emit_clear = False
                            with self._lock:
                                if (
                                    not self._stop_event.is_set()
                                    and not self._paused
                                    and self._mode == TranslateMode.FULLSCREEN
                                    and self._session_id == cur_session
                                ):
                                    self._generation += 1
                                    self._last_motion_ts = now
                                    self._settled_dispatched = False
                                    self._overlay_cleared = True
                                    self._displayed_ocr_sig = ""
                                    self._in_flight_ocr_sig = ""
                                    self._in_flight_gen = -1
                                    self._pending_job = None
                                    should_emit_clear = True
                                    self._worker_cond.notify_all()
                            if should_emit_clear:
                                self._emit_clear()
                        else:
                            with self._lock:
                                if (
                                    not self._stop_event.is_set()
                                    and not self._paused
                                    and self._mode == TranslateMode.FULLSCREEN
                                    and self._session_id == cur_session
                                    and not self._settled_dispatched
                                    and (now - self._last_motion_ts) >= self._settle_delay_sec
                                ):
                                    self._settled_dispatched = True
                                    self._dispatch_job_locked(
                                        _WorkJob(
                                            generation=self._generation,
                                            session_id=self._session_id,
                                            mode=self._mode,
                                            region_logical=self._region_logical,
                                            screen_origin_logical=self._screen_origin_logical,
                                            dpr=self._dpr,
                                            config=self._config,
                                            force_scan=False,
                                        )
                                    )
                    else:
                        # REGION mode: NEVER blank overlay on raw pixel motion (moving movie bg),
                        # instead run fast OCR at ~250ms cadence whenever region pixels change.
                        # OCR Worker (unblocked by HTTP) decides immediately whether text vanished
                        # or changed (< 0.65 similarity) and emits clear_requested in ~100ms.
                        region_thresh = min(self._motion_threshold, float(cfg.diff_threshold))
                        if mad >= region_thresh:
                            region_dirty = True
                            with self._lock:
                                if (
                                    not self._stop_event.is_set()
                                    and not self._paused
                                    and self._mode == TranslateMode.REGION
                                    and self._session_id == cur_session
                                ):
                                    self._last_motion_ts = now

                        if region_dirty and (now - last_region_dispatch_ts) >= self._region_ocr_interval_sec:
                            with self._lock:
                                if (
                                    not self._stop_event.is_set()
                                    and not self._paused
                                    and self._mode == TranslateMode.REGION
                                    and self._session_id == cur_session
                                    and not self._ocr_busy
                                ):
                                    region_dirty = False
                                    last_region_dispatch_ts = now
                                    self._dispatch_job_locked(
                                        _WorkJob(
                                            generation=self._generation,
                                            session_id=self._session_id,
                                            mode=self._mode,
                                            region_logical=self._region_logical,
                                            screen_origin_logical=self._screen_origin_logical,
                                            dpr=self._dpr,
                                            config=self._config,
                                            force_scan=False,
                                        )
                                    )

                elapsed = time.monotonic() - tick_start
                remaining = self._motion_poll_interval_sec - elapsed
                if remaining > 0.0:
                    self._sleep_watcher(remaining)
        finally:
            try:
                self._capturer.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Thread 2: OCR Worker (fast local OCR, NEVER blocked by HTTP)
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    while not self._stop_event.is_set() and self._pending_job is None:
                        self._worker_cond.wait(timeout=0.2)

                    if self._stop_event.is_set():
                        break

                    job = self._pending_job
                    self._pending_job = None
                    if job is None:
                        continue
                    self._ocr_busy = True

                try:
                    self._process_ocr_job(job)
                finally:
                    with self._lock:
                        self._ocr_busy = False
        finally:
            try:
                self._capturer.close()
            except Exception:
                pass

    def _process_ocr_job(self, job: _WorkJob) -> None:
        my_gen = job.generation
        mode = job.mode
        cfg = job.config
        dpr = job.dpr

        if not self._is_generation_active(my_gen):
            return

        # Capture full-resolution source frame for OCR & color sampling.
        try:
            curr_img, capture_bbox = self._capture_current_frame(
                mode=mode,
                region_logical=job.region_logical,
                screen_origin_logical=job.screen_origin_logical,
                dpr=dpr,
            )
        except Exception as exc:
            logger.warning("Worker capture failed: %s", exc)
            self._emit_error(f"Lỗi chụp màn hình: {exc}")
            return

        # GATE (a): Immediately after capturing source image.
        if not self._is_generation_active(my_gen):
            return

        self._emit_status("busy")
        try:
            ocr_lines = self._run_ocr_and_filter(
                image_bgr=curr_img,
                capture_bbox=capture_bbox,
                mode=mode,
                dpr=dpr,
                cfg=cfg,
            )
            if not self._is_generation_active(my_gen):
                return

            blocks = (
                merge_ocr_lines(
                    ocr_lines,
                    cfg.source_lang,
                    image_bgr=curr_img,
                    offset_x=capture_bbox.x,
                    offset_y=capture_bbox.y,
                )
                if ocr_lines
                else []
            )

            # GATE (b): Immediately after OCR + paragraph merging.
            if not self._is_generation_active(my_gen):
                return

            # Empty detection: immediately clear overlay (~100ms) and invalidate any in-flight AI call.
            if not blocks:
                should_clear = False
                with self._lock:
                    if self._is_generation_active_locked(my_gen) and self._session_id == job.session_id:
                        had_state = bool(
                            self._displayed_ocr_sig
                            or self._in_flight_ocr_sig
                            or not self._overlay_cleared
                        )
                        if had_state or mode == TranslateMode.REGION:
                            self._generation += 1
                            self._displayed_ocr_sig = ""
                            self._last_ocr_text_sig = ""
                            self._last_translated_blocks = []
                            self._in_flight_ocr_sig = ""
                            self._in_flight_gen = -1
                            self._overlay_cleared = True
                            self._worker_cond.notify_all()
                            should_clear = had_state or mode == TranslateMode.REGION
                if should_clear:
                    self._emit_clear()
                if self.is_active:
                    self._emit_status("active")
                return

            curr_ocr_sig = normalize_ocr_blocks_signature(blocks)

            if mode == TranslateMode.REGION:
                # REGION smart diff immediately after OCR (BEFORE calling AI):
                # - Similarity >= 0.85 vs in-flight or displayed text -> keep overlay untouched (0 API).
                # - Similarity < 0.65 vs displayed text -> emit clear_requested IMMEDIATELY and bump generation.
                # - Any change (< 0.85) while a previous sentence is in-flight -> bump generation to cancel it.
                should_clear_now = False
                skip_translate = False
                with self._lock:
                    if not self._is_generation_active_locked(my_gen) or self._session_id != job.session_id:
                        return
                    disp_sig = self._displayed_ocr_sig
                    inf_sig = self._in_flight_ocr_sig
                    was_cleared = self._overlay_cleared

                    if inf_sig and not job.force_scan:
                        sim_inf = compute_text_similarity(inf_sig, curr_ocr_sig)
                        if sim_inf >= REGION_KEEP_SIMILARITY_THRESHOLD:
                            skip_translate = True
                        else:
                            # Text changed while previous sentence was still waiting on AI -> cancel old one!
                            self._generation += 1
                            my_gen = self._generation
                            self._in_flight_ocr_sig = ""
                            self._in_flight_gen = -1
                            self._worker_cond.notify_all()
                            if disp_sig and compute_text_similarity(disp_sig, curr_ocr_sig) < REGION_CLEAR_SIMILARITY_THRESHOLD:
                                self._displayed_ocr_sig = ""
                                self._last_translated_blocks = []
                                self._overlay_cleared = True
                                should_clear_now = True
                            elif not was_cleared and sim_inf < REGION_CLEAR_SIMILARITY_THRESHOLD:
                                self._displayed_ocr_sig = ""
                                self._last_translated_blocks = []
                                self._overlay_cleared = True
                                should_clear_now = True
                    elif disp_sig and not job.force_scan:
                        sim_disp = compute_text_similarity(disp_sig, curr_ocr_sig)
                        if sim_disp >= REGION_KEEP_SIMILARITY_THRESHOLD:
                            skip_translate = True
                        elif sim_disp < REGION_CLEAR_SIMILARITY_THRESHOLD:
                            # New dialogue / scrolled text inside region -> clear old overlay immediately!
                            self._generation += 1
                            my_gen = self._generation
                            self._displayed_ocr_sig = ""
                            self._last_translated_blocks = []
                            self._overlay_cleared = True
                            self._worker_cond.notify_all()
                            should_clear_now = True
                        else:
                            # Moderate update (0.65 <= sim < 0.85): keep visible while translating smoothly.
                            self._generation += 1
                            my_gen = self._generation
                            self._worker_cond.notify_all()

                if skip_translate:
                    if self._is_generation_active(my_gen):
                        self._emit_status("active")
                    return

                if should_clear_now:
                    self._emit_clear()
            else:
                # FULLSCREEN text-level dedup: if scroll reverted to >= 90% identical text,
                # rebind cached translations without calling AI.
                with self._lock:
                    if not self._is_generation_active_locked(my_gen) or self._session_id != job.session_id:
                        return
                    prev_sig = self._last_ocr_text_sig
                    prev_blocks = list(self._last_translated_blocks)
                    was_cleared = self._overlay_cleared

                if (
                    not job.force_scan
                    and prev_sig
                    and curr_ocr_sig
                    and compute_text_similarity(prev_sig, curr_ocr_sig) >= self._text_similarity_threshold
                ):
                    if was_cleared and prev_blocks and len(prev_blocks) == len(blocks):
                        enrich_blocks_with_colors(
                            curr_img,
                            blocks,
                            offset_x=capture_bbox.x,
                            offset_y=capture_bbox.y,
                        )
                        rebound = [
                            TranslatedBlock(
                                id=blk.id,
                                original_text=blk.text,
                                translated_text=prev_blk.translated_text,
                                bbox=blk.bbox,
                                bg_color=blk.bg_color,
                                fg_color=blk.fg_color,
                                line_count=blk.line_count,
                            )
                            for blk, prev_blk in zip(blocks, prev_blocks)
                        ]
                        self._emit_blocks(
                            rebound,
                            dpr,
                            my_gen,
                            session_id=job.session_id,
                            displayed_sig=curr_ocr_sig,
                            save_last=True,
                        )
                    if self._is_generation_active(my_gen):
                        self._emit_status("active")
                    return

            enrich_blocks_with_colors(
                curr_img,
                blocks,
                offset_x=capture_bbox.x,
                offset_y=capture_bbox.y,
            )
            if not self._is_generation_active(my_gen):
                return

            # Progressive cache-first rendering right after step (b):
            # Render cached blocks immediately while sending only uncached blocks to AI asynchronously.
            cached_map, uncached_blocks = self._split_cached_blocks(blocks, cfg)
            if cached_map:
                cached_list = [cached_map[b.id] for b in blocks if b.id in cached_map]
                if not self._is_generation_active(my_gen):
                    return
                if not uncached_blocks:
                    self._emit_blocks(
                        cached_list,
                        dpr,
                        my_gen,
                        session_id=job.session_id,
                        displayed_sig=curr_ocr_sig,
                        save_last=True,
                    )
                    if self._is_generation_active(my_gen):
                        self._emit_status("active")
                    return
                # Partial cache hit: show cached blocks immediately while AI translates the rest.
                self._emit_blocks(
                    cached_list,
                    dpr,
                    my_gen,
                    session_id=job.session_id,
                )

            to_translate = uncached_blocks if cached_map else blocks

            # Dispatch asynchronous translation to ThreadPoolExecutor(max_workers=2)
            # so Motion Watcher and REGION OCR remain 100% responsive during slow Cloud HTTP.
            with self._lock:
                if not self._is_generation_active_locked(my_gen) or self._session_id != job.session_id:
                    return
                executor = self._translate_executor
                if executor is None:
                    return
                self._in_flight_ocr_sig = curr_ocr_sig
                self._in_flight_gen = my_gen

            try:
                executor.submit(
                    self._run_translation_task,
                    my_gen,
                    job.session_id,
                    mode,
                    dpr,
                    cfg,
                    blocks,
                    cached_map,
                    to_translate,
                    curr_ocr_sig,
                )
            except RuntimeError:
                with self._lock:
                    if self._in_flight_gen == my_gen:
                        self._in_flight_ocr_sig = ""
                        self._in_flight_gen = -1
        except Exception as exc:
            logger.warning("Pipeline OCR processing error: %s", exc)
            self._emit_error(f"Lỗi xử lý OCR: {exc}")
            if self._is_generation_active(my_gen):
                self._emit_status("active")

    # ------------------------------------------------------------------
    # Stage 3: Async Translation Task (ThreadPoolExecutor)
    # ------------------------------------------------------------------

    def _translate_with_fast_region_fallback(
        self,
        *,
        to_translate: list[TextBlock],
        cfg: AppConfig,
        mode: TranslateMode,
        expected_gen: int,
    ) -> list[TranslatedBlock]:
        """Run translation with a non-blocking slow-cloud fallback for rapid REGION movie subtitles."""
        if (
            mode != TranslateMode.REGION
            or not isinstance(self._translator, SmartTranslator)
            or cfg.is_local_effective()
            or cfg.effective_provider() == "free_fallback"
        ):
            return self._translator.translate_blocks(to_translate, cfg.source_lang)

        with self._lock:
            guard_exec = self._slow_guard_executor

        if guard_exec is None:
            return self._translator.translate_blocks(to_translate, cfg.source_lang)

        try:
            fut = guard_exec.submit(self._translator.translate_blocks, to_translate, cfg.source_lang)
            return fut.result(timeout=REGION_CLOUD_SLOW_FALLBACK_SECONDS)
        except (FutureTimeoutError, Exception) as exc:
            if not self._is_generation_active(expected_gen):
                return []
            logger.warning(
                "Movie Region cloud translation exceeded %.1fs or failed (%s) — falling back smoothly to Google Translate.",
                REGION_CLOUD_SLOW_FALLBACK_SECONDS,
                exc,
            )
            try:
                fb_map = self._translator._translate_via_free_fallback(to_translate, cfg.source_lang)
                if fb_map:
                    self._translator._record_request("Google Dịch (Fallback nhanh)")
                output: list[TranslatedBlock] = []
                for blk in to_translate:
                    tr_text = str(fb_map.get(blk.id, "") or "").strip()
                    if tr_text and self._cache is not None:
                        self._cache.set(cfg.source_lang, cfg.style_preset, blk.text, tr_text)
                    output.append(
                        TranslatedBlock(
                            id=blk.id,
                            original_text=blk.text,
                            translated_text=tr_text if tr_text else blk.text,
                            bbox=blk.bbox,
                            bg_color=blk.bg_color,
                            fg_color=blk.fg_color,
                            line_count=blk.line_count,
                        )
                    )
                return output
            except Exception as fb_exc:
                logger.warning("Movie Region fast fallback failed: %s", fb_exc)
                return []

    def _run_translation_task(
        self,
        my_gen: int,
        session_id: int,
        mode: TranslateMode,
        dpr: float,
        cfg: AppConfig,
        all_blocks: list[TextBlock],
        cached_map: dict[int, TranslatedBlock],
        to_translate: list[TextBlock],
        curr_ocr_sig: str,
    ) -> None:
        try:
            # Cloud rate limiting: 0.25s for REGION (fast movie/game subtitles), 0.5s for FULLSCREEN;
            # Local Ollama has zero rate-limit delay.
            cloud_interval = (
                self._region_cloud_min_interval_sec
                if mode == TranslateMode.REGION
                else self._cloud_min_interval_sec
            )
            is_cloud_call = (
                not cfg.is_local_effective()
                and cloud_interval > 0.0
                and self._translator_needs_network(to_translate, cfg)
            )
            if is_cloud_call:
                while True:
                    with self._lock:
                        if not self._is_generation_active_locked(my_gen) or self._session_id != session_id:
                            return
                        now = time.monotonic()
                        if self._last_cloud_request_ts <= 0.0:
                            self._last_cloud_request_ts = now
                            break
                        elapsed = now - self._last_cloud_request_ts
                        remaining_pace = cloud_interval - elapsed
                        if remaining_pace <= 0.0:
                            self._last_cloud_request_ts = now
                            break
                    if not self._wait_interruptible(remaining_pace, my_gen):
                        return

            # GATE (c): Immediately before sending request to AI.
            if not self._is_generation_active(my_gen):
                return

            newly_translated = self._translate_with_fast_region_fallback(
                to_translate=to_translate,
                cfg=cfg,
                mode=mode,
                expected_gen=my_gen,
            )

            # GATE (d): Immediately after receiving AI response and before emitting blocks_ready.
            if not self._is_generation_active(my_gen):
                return

            if cached_map:
                new_by_id = {tb.id: tb for tb in newly_translated}
                final_blocks: list[TranslatedBlock] = []
                for blk in all_blocks:
                    if blk.id in cached_map:
                        final_blocks.append(cached_map[blk.id])
                    elif blk.id in new_by_id:
                        final_blocks.append(new_by_id[blk.id])
            else:
                final_blocks = list(newly_translated)

            if self._emit_blocks(
                final_blocks,
                dpr,
                my_gen,
                session_id=session_id,
                displayed_sig=curr_ocr_sig,
                save_last=True,
            ):
                self._emit_stats()
                if self._is_generation_active(my_gen):
                    self._emit_status("active")
        except Exception as exc:
            logger.warning("Pipeline translation error: %s", exc)
            self._emit_error(f"Lỗi xử lý dịch: {exc}")
            if self._is_generation_active(my_gen):
                self._emit_status("active")
        finally:
            with self._lock:
                if self._in_flight_gen == my_gen:
                    self._in_flight_ocr_sig = ""
                    self._in_flight_gen = -1
