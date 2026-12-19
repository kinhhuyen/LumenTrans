from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import difflib
import threading
import time

import numpy as np

from models import BBox, SourceLang
from strategies.game_mode.models import GameHUDBlock

DEFAULT_SIMILARITY_THRESHOLD = 0.85
DEFAULT_MAX_COORD_DELTA_PX = 5
TRANSPARENT_SIMILARITY_THRESHOLD = 0.75   # tolerant text match for 3D transparent HUD
TRANSPARENT_MAX_COORD_DELTA_PX = 18       # +-18px anchor tolerance for 3D transparent HUD
TRANSPARENT_MIN_IOU = 0.35                # or bbox IoU >= 0.35 to stay hard-locked
DEFAULT_HUD_CACHE_MAX_ITEMS = 1024
DEFAULT_HUD_CACHE_TTL_SEC = 7200.0  # 2-hour RAM session cache (backed by persistent SQLite)
FUZZY_CACHE_MIN_LEN = 8             # only fuzzy-match strings >= 8 chars
FUZZY_CACHE_MIN_RATIO = 0.90        # >= 90% similarity tolerates 1-char OCR jitter
PATCH_MAX_W = 48
PATCH_MAX_H = 24


def extract_bbox_gray_patch(
    image_bgr: np.ndarray | None,
    bbox: BBox,
    offset_x: int = 0,
    offset_y: int = 0,
    max_w: int = PATCH_MAX_W,
    max_h: int = PATCH_MAX_H,
) -> np.ndarray | None:
    """Extract a compact float32 grayscale thumbnail of the underlying game pixels at ``bbox``."""
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        return None
    h, w = image_bgr.shape[:2]
    if h < 2 or w < 2:
        return None

    lx1 = int(bbox.x) - int(offset_x)
    ly1 = int(bbox.y) - int(offset_y)
    lx2 = int(bbox.x2) - int(offset_x)
    ly2 = int(bbox.y2) - int(offset_y)

    # If the bbox falls completely outside the captured frame, return None
    if lx2 <= 0 or ly2 <= 0 or lx1 >= w or ly1 >= h:
        return None

    cx1 = max(0, min(w - 1, lx1))
    cy1 = max(0, min(h - 1, ly1))
    cx2 = max(cx1 + 1, min(w, lx2))
    cy2 = max(cy1 + 1, min(h, ly2))

    crop = image_bgr[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return None

    tw = min(cw, max(4, int(max_w)))
    th = min(ch, max(4, int(max_h)))
    ys = np.linspace(0, ch - 1, th).astype(np.intp)
    xs = np.linspace(0, cw - 1, tw).astype(np.intp)
    sampled = crop[np.ix_(ys, xs)]

    if sampled.ndim == 2:
        return sampled.astype(np.float32)
    b = sampled[:, :, 0].astype(np.float32)
    g = sampled[:, :, 1].astype(np.float32)
    r = sampled[:, :, 2].astype(np.float32)
    return 0.114 * b + 0.587 * g + 0.299 * r


def compute_patch_mad(
    patch_a: np.ndarray | None,
    patch_b: np.ndarray | None,
) -> float:
    """Compute Mean Absolute Difference (MAD) between two bbox grayscale patches."""
    if patch_a is None or patch_b is None:
        return 255.0
    if patch_a.size == 0 or patch_b.size == 0:
        return 255.0
    if patch_a.shape != patch_b.shape:
        return 255.0
    return float(np.mean(np.abs(patch_a - patch_b)))


def compute_changed_pixel_ratio(
    prev_thumb: np.ndarray | None,
    curr_thumb: np.ndarray | None,
    pixel_diff_thresh: float = 14.0,
) -> float:
    """Return fraction [0.0, 1.0] of thumbnail pixels that changed strongly (camera pan detector)."""
    if prev_thumb is None or curr_thumb is None:
        return 0.0
    if prev_thumb.size == 0 or curr_thumb.size == 0 or prev_thumb.shape != curr_thumb.shape:
        return 1.0
    diff = np.abs(prev_thumb - curr_thumb)
    return float(np.mean(diff >= float(pixel_diff_thresh)))


def extract_foreground_mask(
    image_bgr: np.ndarray | None,
    bbox: BBox,
    offset_x: int = 0,
    offset_y: int = 0,
    max_w: int = PATCH_MAX_W,
    max_h: int = PATCH_MAX_H,
) -> np.ndarray | None:
    """Extract binary mask of high-contrast bright text strokes inside ``bbox`` for transparent HUDs."""
    gray = extract_bbox_gray_patch(
        image_bgr,
        bbox,
        offset_x=offset_x,
        offset_y=offset_y,
        max_w=max_w,
        max_h=max_h,
    )
    if gray is None or gray.size == 0:
        return None
    hi = float(np.percentile(gray, 82))
    lo = float(np.percentile(gray, 35))
    if (hi - lo) < 18.0:
        # Uniform region without text strokes
        return np.zeros(gray.shape, dtype=np.bool_)
    thresh = lo + 0.65 * (hi - lo)
    return gray >= thresh


def compute_mask_iou(mask_a: np.ndarray | None, mask_b: np.ndarray | None) -> float:
    """Compute Intersection-over-Union [0.0, 1.0] between two foreground text stroke masks."""
    if mask_a is None or mask_b is None or mask_a.shape != mask_b.shape:
        return 0.0
    inter = int(np.count_nonzero(mask_a & mask_b))
    union = int(np.count_nonzero(mask_a | mask_b))
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def _normalize_hud_text(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def text_similarity(a: str, b: str) -> float:
    na = _normalize_hud_text(a)
    nb = _normalize_hud_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return float(difflib.SequenceMatcher(None, na, nb).ratio())


def bbox_coord_delta(a: BBox, b: BBox) -> int:
    """Maximum coordinate drift (px) between two bounding boxes."""
    return max(
        abs(a.x - b.x),
        abs(a.y - b.y),
        abs(a.x2 - b.x2),
        abs(a.y2 - b.y2),
    )


def bbox_iou(a: BBox, b: BBox) -> float:
    """Intersection-over-Union [0.0, 1.0] between two bounding boxes."""
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


class ShortTermHUDCache:
    """Fast in-memory TTL + LRU cache with >=90% fuzzy match (len>=8) for recurring HUD phrases."""

    def __init__(
        self,
        max_items: int = DEFAULT_HUD_CACHE_MAX_ITEMS,
        ttl_seconds: float = DEFAULT_HUD_CACHE_TTL_SEC,
        fuzzy_min_len: int = FUZZY_CACHE_MIN_LEN,
        fuzzy_min_ratio: float = FUZZY_CACHE_MIN_RATIO,
    ) -> None:
        self._max_items = max(16, int(max_items))
        self._ttl_seconds = max(10.0, float(ttl_seconds))
        self._fuzzy_min_len = max(4, int(fuzzy_min_len))
        self._fuzzy_min_ratio = max(0.75, min(1.0, float(fuzzy_min_ratio)))
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, str], tuple[str, float]] = OrderedDict()

    def get(self, lang: SourceLang, text: str, *, allow_fuzzy: bool = True) -> str | None:
        norm = _normalize_hud_text(text)
        if not norm:
            return None
        lang_val = SourceLang.from_value(lang).value
        key = (lang_val, norm)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is not None:
                translated, expires_at = entry
                if now < expires_at:
                    self._store.move_to_end(key)
                    return translated
                del self._store[key]

            # Fuzzy cache match (>= 90% for strings >= 8 chars) to absorb 1-char OCR noise
            if not allow_fuzzy or len(norm) < self._fuzzy_min_len:
                return None

            norm_len = len(norm)
            min_cand_len = int(norm_len * 0.85)
            max_cand_len = int(norm_len * 1.18) + 1
            best_ratio = 0.0
            best_key: tuple[str, str] | None = None
            best_translation: str | None = None

            for cand_key, (cand_tr, expires_at) in reversed(self._store.items()):
                if cand_key[0] != lang_val or now >= expires_at:
                    continue
                cand_text = cand_key[1]
                clen = len(cand_text)
                if clen < min_cand_len or clen > max_cand_len:
                    continue
                ratio = difflib.SequenceMatcher(None, norm, cand_text).ratio()
                if ratio >= self._fuzzy_min_ratio and ratio > best_ratio:
                    best_ratio = ratio
                    best_key = cand_key
                    best_translation = cand_tr
                    if ratio >= 0.97:
                        break

            if best_key is not None and best_translation is not None:
                self._store.move_to_end(best_key)
                return best_translation
            return None

    def set(self, lang: SourceLang, text: str, translated: str) -> None:
        norm = _normalize_hud_text(text)
        cleaned = str(translated or "").strip()
        if not norm or not cleaned:
            return
        key = (SourceLang.from_value(lang).value, norm)
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._store[key] = (cleaned, expires_at)
            self._store.move_to_end(key)
            while len(self._store) > self._max_items:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


@dataclass
class _TrackedBox:
    original_text: str
    translated_text: str
    bbox: BBox
    bg_color: tuple[int, int, int]
    fg_color: tuple[int, int, int]
    align: str
    expand_dir: str
    max_expand_left_px: int
    max_expand_right_px: int
    locked_font_px: int | None
    is_paragraph: bool = False
    line_count: int = 1
    avg_line_height: int = 0
    bg_type: str = "solid_bg"
    panel_bounds: BBox | None = None


class HUDStabilizer:
    """Per-box temporal anti-flicker filter for Game Mode.

    If an incoming OCR box has text similarity >= 85% and coordinate drift < 5px
    compared to a tracked box from the previous frame, the stabilizer reuses the exact
    previous bbox, font size, colors, and translation — preventing text jitter and
    unnecessary re-translation / re-rendering.
    """

    def __init__(
        self,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        max_coord_delta_px: int = DEFAULT_MAX_COORD_DELTA_PX,
    ) -> None:
        self._sim_threshold = float(similarity_threshold)
        self._max_delta_px = int(max_coord_delta_px)
        self._lock = threading.Lock()
        self._prev_boxes: list[_TrackedBox] = []

    def reset(self) -> None:
        with self._lock:
            self._prev_boxes.clear()

    def match_previous(
        self,
        candidates: list[GameHUDBlock],
    ) -> tuple[list[GameHUDBlock], list[GameHUDBlock], bool]:
        """Match current frame candidates against previous frame tracked boxes.

        Returns:
            ``(stabilized_all, needs_translation, unchanged_from_prev)``
            - ``stabilized_all``: list of GameHUDBlocks in order; matched boxes retain
              previous bbox, font_px, colors, and translated_text.
            - ``needs_translation``: subset of blocks that did NOT match a previous box
              and still have empty ``translated_text``.
            - ``unchanged_from_prev``: True if EVERY block matched previous frame AND
              block count is identical (so the overlay does not even need a redraw).
        """
        with self._lock:
            prev_snapshot = list(self._prev_boxes)

        used_prev: set[int] = set()
        stabilized: list[GameHUDBlock] = []
        needs_translation: list[GameHUDBlock] = []
        matched_count = 0

        for cand in candidates:
            best_idx = -1
            best_score = -1.0

            for p_idx, prev in enumerate(prev_snapshot):
                if p_idx in used_prev:
                    continue
                if bool(cand.is_paragraph) != bool(prev.is_paragraph):
                    continue

                is_transparent = (cand.bg_type == "transparent_hud") or (prev.bg_type == "transparent_hud")
                delta = bbox_coord_delta(cand.bbox, prev.bbox)

                if is_transparent:
                    # 3D transparent HUD: allow +-18px drift OR bbox IoU >= 0.35, and >= 75% text similarity;
                    # once matched, HARD-LOCK prev bbox/size/font_px so text never shakes by 1px!
                    iou = bbox_iou(cand.bbox, prev.bbox)
                    if delta > TRANSPARENT_MAX_COORD_DELTA_PX and iou < TRANSPARENT_MIN_IOU:
                        continue
                    sim = text_similarity(cand.original_text, prev.original_text)
                    if sim < TRANSPARENT_SIMILARITY_THRESHOLD:
                        continue
                    score = sim + (iou * 0.2) - (delta * 0.002)
                else:
                    if delta >= self._max_delta_px:
                        continue
                    sim = text_similarity(cand.original_text, prev.original_text)
                    if sim < self._sim_threshold:
                        continue
                    score = sim - (delta * 0.005)

                if score > best_score:
                    best_score = score
                    best_idx = p_idx

            if best_idx >= 0:
                used_prev.add(best_idx)
                matched_count += 1
                prev = prev_snapshot[best_idx]
                stabilized.append(
                    GameHUDBlock(
                        id=cand.id,
                        original_text=prev.original_text,
                        translated_text=prev.translated_text,
                        bbox=prev.bbox,
                        bg_color=prev.bg_color,
                        fg_color=prev.fg_color,
                        align=prev.align,
                        expand_dir=prev.expand_dir,
                        max_expand_left_px=prev.max_expand_left_px,
                        max_expand_right_px=prev.max_expand_right_px,
                        locked_font_px=prev.locked_font_px,
                        stable_key=_normalize_hud_text(prev.original_text),
                        obstacle_bboxes=list(cand.obstacle_bboxes),
                        is_paragraph=prev.is_paragraph,
                        line_count=prev.line_count,
                        avg_line_height=prev.avg_line_height,
                        bg_type=prev.bg_type,
                        panel_bounds=prev.panel_bounds if prev.panel_bounds is not None else cand.panel_bounds,
                    )
                )
            else:
                stabilized.append(cand)
                if not cand.translated_text:
                    needs_translation.append(cand)

        unchanged = (
            len(candidates) == len(prev_snapshot)
            and matched_count == len(candidates)
            and len(needs_translation) == 0
        )
        return (stabilized, needs_translation, unchanged)

    def commit(self, rendered_blocks: list[GameHUDBlock]) -> None:
        """Store the currently rendered GameHUDBlocks as the reference for the next frame."""
        tracked: list[_TrackedBox] = []
        for blk in rendered_blocks:
            if not blk.translated_text:
                continue
            tracked.append(
                _TrackedBox(
                    original_text=blk.original_text,
                    translated_text=blk.translated_text,
                    bbox=blk.bbox,
                    bg_color=blk.bg_color,
                    fg_color=blk.fg_color,
                    align=blk.align,
                    expand_dir=blk.expand_dir,
                    max_expand_left_px=blk.max_expand_left_px,
                    max_expand_right_px=blk.max_expand_right_px,
                    locked_font_px=blk.locked_font_px,
                    is_paragraph=blk.is_paragraph,
                    line_count=blk.line_count,
                    avg_line_height=blk.avg_line_height,
                    bg_type=blk.bg_type,
                    panel_bounds=blk.panel_bounds,
                )
            )
        with self._lock:
            self._prev_boxes = tracked
