from __future__ import annotations

import threading
from typing import Any

import mss
from mss.exception import ScreenShotError
import numpy as np

from models import BBox

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


_DIFF_WIDTH = 160
_DIFF_HEIGHT = 90


def _downsample_gray(img: np.ndarray, width: int = _DIFF_WIDTH, height: int = _DIFF_HEIGHT) -> np.ndarray:
    """Convert BGR/BGRA/gray image to a float32 grayscale thumbnail of shape (height, width)."""
    arr = np.asarray(img)
    if cv2 is not None:
        if arr.ndim == 2:
            gray = arr
        elif arr.shape[2] == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            gray = arr[:, :, 0]
        interp = cv2.INTER_AREA if (gray.shape[0] >= height and gray.shape[1] >= width) else cv2.INTER_LINEAR
        small = cv2.resize(gray, (width, height), interpolation=interp)
        return small.astype(np.float32)

    # Pure NumPy fallback when cv2 is unavailable.
    h, w = arr.shape[:2]
    ys = np.linspace(0, max(0, h - 1), height).astype(np.intp)
    xs = np.linspace(0, max(0, w - 1), width).astype(np.intp)
    sampled = arr[np.ix_(ys, xs)]
    if sampled.ndim == 2:
        return sampled.astype(np.float32)
    b = sampled[:, :, 0].astype(np.float32)
    g = sampled[:, :, 1].astype(np.float32)
    r = sampled[:, :, 2].astype(np.float32)
    return 0.114 * b + 0.587 * g + 0.299 * r


def compute_thumbnail_gray(
    img: np.ndarray,
    width: int = _DIFF_WIDTH,
    height: int = _DIFF_HEIGHT,
) -> np.ndarray:
    """Compute a compact (height, width) float32 grayscale thumbnail for fast motion diffing."""
    return _downsample_gray(img, width=width, height=height)


def compute_thumbnail_mad(
    prev_thumb: np.ndarray | None,
    curr_thumb: np.ndarray | None,
) -> float:
    """Compute Mean Absolute Difference (MAD) between two precomputed grayscale thumbnails."""
    if prev_thumb is None or curr_thumb is None:
        return 255.0
    if prev_thumb.size == 0 or curr_thumb.size == 0:
        return 255.0
    if prev_thumb.shape != curr_thumb.shape:
        return 255.0
    return float(np.mean(np.abs(prev_thumb - curr_thumb)))


def has_frame_changed(
    prev_img: np.ndarray | None,
    curr_img: np.ndarray,
    threshold: float = 4.0,
) -> tuple[bool, float]:
    """Compare two BGR frames via 160x90 grayscale MAD (Mean Absolute Difference).

    Returns ``(changed, mad_score)``. Always returns ``(True, 255.0)`` when
    ``prev_img`` is ``None``, either frame is empty, or frame shapes differ.
    """
    if prev_img is None or curr_img is None:
        return (True, 255.0)
    if prev_img.size == 0 or curr_img.size == 0:
        return (True, 255.0)
    if prev_img.shape != curr_img.shape:
        return (True, 255.0)

    prev_small = _downsample_gray(prev_img)
    curr_small = _downsample_gray(curr_img)
    mad_score = float(np.mean(np.abs(prev_small - curr_small)))
    thresh = float(threshold)
    changed = (mad_score >= thresh) if thresh > 0.0 else (mad_score > 0.0)
    return (changed, mad_score)


class ScreenCapturer:
    """Thread-safe screen capturer backed by per-thread ``mss.mss()`` instances."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _get_sct(self) -> Any:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def _reset_sct(self) -> Any:
        self.close()
        return self._get_sct()

    @staticmethod
    def _monitor_to_bbox(monitor: dict[str, Any]) -> BBox:
        return BBox(
            x=int(monitor.get("left", 0)),
            y=int(monitor.get("top", 0)),
            w=max(1, int(monitor.get("width", 1))),
            h=max(1, int(monitor.get("height", 1))),
        )

    def _get_virtual_bounds(self, sct: Any) -> BBox:
        monitors = sct.monitors
        if not monitors:
            return BBox(x=0, y=0, w=1, h=1)
        return self._monitor_to_bbox(monitors[0])

    def get_primary_monitor_bbox(self) -> BBox:
        """Return primary monitor bounds in physical screen pixel coordinates."""
        sct = self._get_sct()
        monitors = sct.monitors
        if len(monitors) >= 2:
            return self._monitor_to_bbox(monitors[1])
        if monitors:
            return self._monitor_to_bbox(monitors[0])
        return BBox(x=0, y=0, w=1, h=1)

    def _grab_bgr(self, rect: dict[str, int]) -> np.ndarray:
        sct = self._get_sct()
        try:
            shot = sct.grab(rect)
        except ScreenShotError:
            sct = self._reset_sct()
            shot = sct.grab(rect)
        # mss ScreenShot buffer is BGRA uint8; convert to C-contiguous BGR uint8 (H, W, 3).
        bgra = np.asarray(shot, dtype=np.uint8)
        return np.ascontiguousarray(bgra[:, :, :3])

    def capture_fullscreen(self) -> tuple[np.ndarray, BBox]:
        """Capture the primary monitor and return ``(image_bgr, monitor_bbox)``."""
        bbox = self.get_primary_monitor_bbox()
        rect = {"left": bbox.x, "top": bbox.y, "width": bbox.w, "height": bbox.h}
        image_bgr = self._grab_bgr(rect)
        return (image_bgr, bbox)

    def capture_region(self, bbox: BBox) -> np.ndarray:
        """Capture a physical screen region safely clamped to screen bounds."""
        sct = self._get_sct()
        bounds = self._get_virtual_bounds(sct)

        # Clamp coordinates strictly inside the virtual screen bounds.
        max_x1 = bounds.x2 - 1
        max_y1 = bounds.y2 - 1
        x1 = max(bounds.x, min(int(bbox.x), max_x1))
        y1 = max(bounds.y, min(int(bbox.y), max_y1))
        x2 = max(x1 + 1, min(int(bbox.x2), bounds.x2))
        y2 = max(y1 + 1, min(int(bbox.y2), bounds.y2))

        rect = {
            "left": x1,
            "top": y1,
            "width": max(1, x2 - x1),
            "height": max(1, y2 - y1),
        }
        return self._grab_bgr(rect)

    def close(self) -> None:
        """Safely close and discard the current thread's ``mss`` instance."""
        sct = getattr(self._local, "sct", None)
        self._local.sct = None
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass

    def __enter__(self) -> "ScreenCapturer":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
