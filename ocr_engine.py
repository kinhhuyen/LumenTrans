from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any

import numpy as np

from models import BBox, OCRLine, SourceLang

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    from rapidocr import EngineType, LangRec, RapidOCR
except ImportError as exc:  # pragma: no cover
    raise ImportError("rapidocr is required for OCREngine") from exc


logger = logging.getLogger(__name__)

FULLSCREEN_MAX_OCR_WIDTH = 1280
DEFAULT_MIN_CONFIDENCE = 0.65
MIN_LINE_HEIGHT_LOGICAL_PX = 10.0
TASKBAR_HEIGHT_LOGICAL_PX = 48.0
BROWSER_TOP_BAR_LOGICAL_PX = 84.0
MIN_SCREEN_HEIGHT_FOR_CHROME_FILTER = 360.0
MAX_UNBROKEN_NON_CJK_LEN = 30

_URL_SUBSTRINGS = (
    "http://",
    "https://",
    "www.",
    "utm_",
    "://",
    ".com/",
    ".org/",
    ".net/",
    ".io/",
    ".gov/",
    ".edu/",
    ".co/",
    ".vn/",
    ".app/",
    ".dev/",
    ".html",
    ".htm",
    ".php",
    ".aspx",
)

_URL_DOMAIN_PATH_RE = re.compile(
    r"(?:^|[\s(\[])[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]{2,})+(?:/[^\s]*|\?[^\s]*)",
    re.IGNORECASE,
)

# CJK Unified Ideographs, Hiragana, Katakana, Hangul (languages that do not use spaces).
_CJK_CHAR_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)


def is_url_or_noise_text(text: str) -> bool:
    """Return True if an OCR line looks like a URL, tracking link, or non-prose unbroken token."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return True

    lower = cleaned.lower()
    for marker in _URL_SUBSTRINGS:
        if marker in lower:
            return True

    if _URL_DOMAIN_PATH_RE.search(cleaned):
        return True

    has_cjk = _CJK_CHAR_RE.search(cleaned) is not None

    # Entire line > 30 chars without any whitespace (excluding CJK prose which omits spaces).
    if not has_cjk and len(cleaned) > MAX_UNBROKEN_NON_CJK_LEN and not any(ch.isspace() for ch in cleaned):
        return True

    # Any whitespace-delimited token > 30 non-CJK chars with URL/path punctuation.
    if not has_cjk:
        for token in cleaned.split():
            if len(token) > MAX_UNBROKEN_NON_CJK_LEN and any(
                ch in token for ch in ("/", "?", "&", "=", "_", "%", ".")
            ):
                return True

    return False


def filter_ocr_lines(
    lines: list[OCRLine],
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    dpr: float = 1.0,
    is_fullscreen: bool = False,
    screen_bbox: BBox | None = None,
    min_height_logical: float = MIN_LINE_HEIGHT_LOGICAL_PX,
    taskbar_height_logical: float = TASKBAR_HEIGHT_LOGICAL_PX,
    top_bar_height_logical: float = BROWSER_TOP_BAR_LOGICAL_PX,
) -> list[OCRLine]:
    """Filter out low-confidence, tiny-illustration, URL/chrome, and taskbar OCR noise."""
    if not lines:
        return []

    scale = float(dpr) if dpr and dpr > 0 else 1.0
    conf_thresh = max(0.0, min(1.0, float(min_confidence)))
    min_h_logical = max(0.0, float(min_height_logical))

    apply_chrome_bands = False
    screen_y = 0
    screen_h_logical = 0.0
    if is_fullscreen and screen_bbox is not None:
        screen_h_logical = float(screen_bbox.h) / scale
        if screen_h_logical >= MIN_SCREEN_HEIGHT_FOR_CHROME_FILTER:
            apply_chrome_bands = True
            screen_y = int(screen_bbox.y)

    filtered: list[OCRLine] = []
    for line in lines:
        cleaned = str(line.text or "").strip()
        if not cleaned:
            continue
        if float(line.confidence) < conf_thresh:
            continue
        if (float(line.bbox.h) / scale) < min_h_logical:
            continue
        if is_url_or_noise_text(cleaned):
            continue

        if apply_chrome_bands:
            rel_top_l = float(line.bbox.y - screen_y) / scale
            rel_bottom_l = float(line.bbox.y2 - screen_y) / scale
            rel_cy_l = (rel_top_l + rel_bottom_l) / 2.0

            # Exclude Windows Taskbar band (bottom 48px logical).
            taskbar_top_l = screen_h_logical - float(taskbar_height_logical)
            if rel_cy_l >= taskbar_top_l or rel_top_l >= taskbar_top_l:
                continue

            # Exclude top browser title / tab / URL bar strip.
            if rel_cy_l <= float(top_bar_height_logical):
                continue

        filtered.append(line)

    return filtered


def _resize_bgr(image_bgr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    orig_h, orig_w = image_bgr.shape[:2]
    ys = np.linspace(0, max(0, orig_h - 1), new_h).astype(np.intp)
    xs = np.linspace(0, max(0, orig_w - 1), new_w).astype(np.intp)
    return np.ascontiguousarray(image_bgr[np.ix_(ys, xs)])


def _cpu_thread_count() -> int:
    cpus = os.cpu_count() or 4
    return max(1, min(4, cpus))


def _resolve_lang_rec(lang: SourceLang) -> Any | None:
    if lang == SourceLang.JA:
        return getattr(LangRec, "JAPAN", None)
    if lang == SourceLang.EN:
        return getattr(LangRec, "EN", None)
    return getattr(LangRec, "CH", None)


class OCREngine:
    """CPU-only ONNX RapidOCR wrapper with lazy per-language caching (0 GB VRAM)."""

    def __init__(self, limit_side_len: int = FULLSCREEN_MAX_OCR_WIDTH) -> None:
        self._limit_side_len = max(320, int(limit_side_len))
        self._init_lock = threading.Lock()
        self._engines: dict[SourceLang, RapidOCR] = {}
        self._infer_locks: dict[SourceLang, threading.Lock] = {}

    def _base_params(self) -> dict[str, Any]:
        threads = _cpu_thread_count()
        return {
            "Global.use_det": True,
            "Global.use_cls": False,
            "Global.use_rec": True,
            "Global.log_level": "error",
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Det.limit_type": "max",
            "Det.limit_side_len": self._limit_side_len,
            "EngineConfig.onnxruntime.use_cuda": False,
            "EngineConfig.onnxruntime.use_dml": False,
            "EngineConfig.onnxruntime.use_cann": False,
            "EngineConfig.onnxruntime.use_coreml": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }

    def _build_engine(self, lang: SourceLang) -> RapidOCR:
        params = self._base_params()
        lang_rec = _resolve_lang_rec(lang)
        if lang_rec is not None:
            params["Rec.lang_type"] = lang_rec

        try:
            return RapidOCR(params=params)
        except Exception as exc:
            logger.warning(
                "Failed to initialize RapidOCR for lang=%s with language-specific params (%s); "
                "falling back to default CPU ONNX engine.",
                lang.value,
                exc,
            )

        # Safe fallback: default CPU ONNX configuration without language override.
        fallback_params = self._base_params()
        try:
            return RapidOCR(params=fallback_params)
        except Exception as exc:
            logger.warning(
                "Fallback RapidOCR init with base params failed (%s); using bare RapidOCR().",
                exc,
            )
            return RapidOCR()

    def _get_engine(self, lang: SourceLang) -> tuple[RapidOCR, threading.Lock]:
        engine = self._engines.get(lang)
        infer_lock = self._infer_locks.get(lang)
        if engine is not None and infer_lock is not None:
            return (engine, infer_lock)

        with self._init_lock:
            engine = self._engines.get(lang)
            infer_lock = self._infer_locks.get(lang)
            if engine is None or infer_lock is None:
                engine = self._build_engine(lang)
                infer_lock = threading.Lock()
                self._engines[lang] = engine
                self._infer_locks[lang] = infer_lock
            return (engine, infer_lock)

    def _get_fallback_engine(self) -> tuple[RapidOCR, threading.Lock]:
        with self._init_lock:
            if SourceLang.ZH in self._engines and SourceLang.ZH in self._infer_locks:
                return (self._engines[SourceLang.ZH], self._infer_locks[SourceLang.ZH])
            fallback_params = self._base_params()
            try:
                engine = RapidOCR(params=fallback_params)
            except Exception:
                engine = RapidOCR()
            infer_lock = threading.Lock()
            self._engines[SourceLang.ZH] = engine
            self._infer_locks[SourceLang.ZH] = infer_lock
            return (engine, infer_lock)

    @staticmethod
    def _polygon_to_bbox(
        poly: Any,
        offset_x: int,
        offset_y: int,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> BBox | None:
        pts = np.asarray(poly, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
            return None
        x1 = float(np.min(pts[:, 0])) * scale_x
        y1 = float(np.min(pts[:, 1])) * scale_y
        x2 = float(np.max(pts[:, 0])) * scale_x
        y2 = float(np.max(pts[:, 1])) * scale_y
        return BBox.from_xyxy(x1, y1, x2, y2).offset(offset_x, offset_y)

    @classmethod
    def _parse_output(
        cls,
        result: Any,
        offset_x: int,
        offset_y: int,
        min_confidence: float,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> list[OCRLine]:
        if result is None:
            return []

        boxes = getattr(result, "boxes", None)
        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)

        lines: list[OCRLine] = []

        # Primary RapidOCR v3 RapidOCROutput path.
        if boxes is not None and txts is not None and scores is not None:
            if len(boxes) == 0 or len(txts) == 0:
                return []
            for poly, text, score in zip(boxes, txts, scores):
                cleaned = str(text or "").strip()
                if not cleaned:
                    continue
                conf = float(score)
                if conf < min_confidence:
                    continue
                bbox = cls._polygon_to_bbox(poly, offset_x, offset_y, scale_x=scale_x, scale_y=scale_y)
                if bbox is None:
                    continue
                lines.append(OCRLine(text=cleaned, bbox=bbox, confidence=conf))
            return lines

        # Defensive fallback if an older/custom tuple format (items, elapse) is returned.
        if isinstance(result, tuple) and result:
            items = result[0]
            if not items:
                return []
            for item in items:
                if not isinstance(item, (list, tuple)) or len(item) < 3:
                    continue
                poly, text, score = item[0], item[1], item[2]
                cleaned = str(text or "").strip()
                if not cleaned:
                    continue
                conf = float(score)
                if conf < min_confidence:
                    continue
                bbox = cls._polygon_to_bbox(poly, offset_x, offset_y, scale_x=scale_x, scale_y=scale_y)
                if bbox is None:
                    continue
                lines.append(OCRLine(text=cleaned, bbox=bbox, confidence=conf))
            return lines

        return []

    def recognize(
        self,
        image_bgr: np.ndarray,
        lang: SourceLang,
        offset_x: int = 0,
        offset_y: int = 0,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        *,
        is_fullscreen: bool = False,
        dpr: float = 1.0,
        filter_noise: bool = True,
    ) -> list[OCRLine]:
        """Run CPU ONNX OCR on a BGR numpy image and return physical-coordinate ``OCRLine`` items.

        In FULLSCREEN mode, images wider than 1280px are proportionally downscaled to 1280px
        before RapidOCR inference (2-3x faster), then coordinates are multiplied back by the
        exact scale factor to recover original physical pixel coordinates.
        In REGION mode, 100% original resolution is preserved.
        """
        if image_bgr is None:
            return []
        arr = np.asarray(image_bgr)
        if arr.size == 0 or arr.ndim < 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            return []

        orig_h, orig_w = int(arr.shape[0]), int(arr.shape[1])
        scale_x = 1.0
        scale_y = 1.0
        ocr_input = arr

        if is_fullscreen and orig_w > FULLSCREEN_MAX_OCR_WIDTH:
            new_w = FULLSCREEN_MAX_OCR_WIDTH
            new_h = max(2, int(round(orig_h * (FULLSCREEN_MAX_OCR_WIDTH / float(orig_w)))))
            ocr_input = _resize_bgr(arr, new_w, new_h)
            scale_x = float(orig_w) / float(new_w)
            scale_y = float(orig_h) / float(new_h)

        lang_enum = SourceLang.from_value(lang)
        conf_thresh = max(0.0, min(1.0, float(min_confidence)))
        ox = int(offset_x)
        oy = int(offset_y)

        engine, infer_lock = self._get_engine(lang_enum)
        try:
            with infer_lock:
                result = engine(ocr_input, text_score=conf_thresh)
        except Exception as exc:
            # In RapidOCR v3, model downloads happen lazily on first inference too;
            # if a language-specific model fails on first run, fall back safely.
            logger.warning(
                "RapidOCR inference failed for lang=%s (%s); retrying with fallback engine.",
                lang_enum.value,
                exc,
            )
            if lang_enum != SourceLang.ZH:
                try:
                    fb_engine, fb_lock = self._get_fallback_engine()
                    with self._init_lock:
                        self._engines[lang_enum] = fb_engine
                        self._infer_locks[lang_enum] = fb_lock
                    with fb_lock:
                        result = fb_engine(ocr_input, text_score=conf_thresh)
                except Exception as fb_exc:
                    logger.warning("Fallback OCR inference also failed: %s", fb_exc)
                    return []
            else:
                return []

        raw_lines = self._parse_output(
            result,
            offset_x=ox,
            offset_y=oy,
            min_confidence=conf_thresh,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        if not filter_noise:
            return raw_lines

        return filter_ocr_lines(
            raw_lines,
            min_confidence=conf_thresh,
            dpr=dpr,
            is_fullscreen=is_fullscreen,
            screen_bbox=BBox(x=ox, y=oy, w=orig_w, h=orig_h),
        )
