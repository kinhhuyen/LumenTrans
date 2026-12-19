from __future__ import annotations

import numpy as np

from color_sampler import (
    CRISP_DARK_TEXT,
    CRISP_LIGHT_TEXT,
    contrast_ratio,
    relative_luminance,
)
from models import BBox

EDGE_RING_PX = 2
CLASSIFY_RING_PX = 3
SOLID_BG_MAX_STD = 18.0       # outer ring RGB std <= 18 -> solid panel/tooltip; > 18 -> transparent 3D HUD
PANEL_COLOR_TOL = 32.0        # color deviation tolerance when scanning outward for UI panel walls
PANEL_MAX_SCAN_PX = 480       # max outward scan distance in physical px
PANEL_BORDER_CONFIRM_PX = 3   # consecutive non-matching px required to confirm panel boundary
MIN_HUD_CONTRAST = 4.5
DEFAULT_HUD_BG: tuple[int, int, int] = (20, 24, 32)
DEFAULT_HUD_FG: tuple[int, int, int] = CRISP_LIGHT_TEXT


def _clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _normalize_bgr(image_bgr: np.ndarray | None) -> np.ndarray | None:
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        return None
    if image_bgr.ndim == 2:
        return np.repeat(image_bgr[:, :, None], 3, axis=2)
    if image_bgr.ndim == 3 and image_bgr.shape[2] >= 3:
        return image_bgr[:, :, :3]
    return None


def sample_hud_edge_colors(
    image_bgr: np.ndarray,
    bbox: BBox,
    offset_x: int = 0,
    offset_y: int = 0,
    ring_px: int = EDGE_RING_PX,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Sample average edge color from a 2px ring immediately outside ``bbox`` and crisp HUD text color.

    Uses trimmed mean (15th-85th percentile) on the 2px outer ring so bright highlights or
    stray icon edges don't skew the HUD backing color.
    """
    img = _normalize_bgr(image_bgr)
    if img is None:
        return (DEFAULT_HUD_BG, DEFAULT_HUD_FG)

    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return (DEFAULT_HUD_BG, DEFAULT_HUD_FG)

    local_x1 = int(bbox.x) - int(offset_x)
    local_y1 = int(bbox.y) - int(offset_y)
    local_x2 = int(bbox.x2) - int(offset_x)
    local_y2 = int(bbox.y2) - int(offset_y)

    cx1 = max(0, min(w - 1, local_x1))
    cy1 = max(0, min(h - 1, local_y1))
    cx2 = max(cx1 + 1, min(w, local_x2))
    cy2 = max(cy1 + 1, min(h, local_y2))

    r = max(1, int(ring_px))
    ox1 = max(0, cx1 - r)
    oy1 = max(0, cy1 - r)
    ox2 = min(w, cx2 + r)
    oy2 = min(h, cy2 + r)

    strips: list[np.ndarray] = []
    if oy1 < cy1 and ox1 < ox2:
        strips.append(img[oy1:cy1, ox1:ox2].reshape(-1, 3))
    if cy2 < oy2 and ox1 < ox2:
        strips.append(img[cy2:oy2, ox1:ox2].reshape(-1, 3))
    if ox1 < cx1 and cy1 < cy2:
        strips.append(img[cy1:cy2, ox1:cx1].reshape(-1, 3))
    if cx2 < ox2 and cy1 < cy2:
        strips.append(img[cy1:cy2, cx2:ox2].reshape(-1, 3))

    if strips:
        ring_bgr = np.concatenate(strips, axis=0)
    else:
        ring_bgr = img[cy1:cy2, cx1:cx2].reshape(-1, 3)

    if ring_bgr.shape[0] == 0:
        return (DEFAULT_HUD_BG, DEFAULT_HUD_FG)

    ring_rgb = ring_bgr[:, ::-1].astype(np.float32, copy=False)

    # Trimmed mean on luma-sorted pixels to blend smoothly without being pulled by HUD borders/icons
    if ring_rgb.shape[0] >= 12:
        luma = 0.299 * ring_rgb[:, 0] + 0.587 * ring_rgb[:, 1] + 0.114 * ring_rgb[:, 2]
        order = np.argsort(luma)
        lo_idx = int(len(order) * 0.15)
        hi_idx = max(lo_idx + 1, int(len(order) * 0.85))
        trimmed = ring_rgb[order[lo_idx:hi_idx]]
        mean_rgb = np.mean(trimmed, axis=0)
    else:
        mean_rgb = np.mean(ring_rgb, axis=0)

    bg_rgb = (_clamp_u8(mean_rgb[0]), _clamp_u8(mean_rgb[1]), _clamp_u8(mean_rgb[2]))

    # Sample foreground color from interior strokes farthest from bg_rgb
    interior = img[cy1:cy2, cx1:cx2]
    fg_rgb = _sample_hud_fg(interior, bg_rgb)
    return (bg_rgb, fg_rgb)


def _sample_hud_fg(
    interior_bgr: np.ndarray,
    bg_rgb: tuple[int, int, int],
) -> tuple[int, int, int]:
    bg_lum = relative_luminance(bg_rgb)
    light_cr = contrast_ratio(bg_rgb, CRISP_LIGHT_TEXT)
    dark_cr = contrast_ratio(bg_rgb, CRISP_DARK_TEXT)
    fallback_fg = CRISP_DARK_TEXT if (dark_cr >= light_cr and bg_lum > 0.22) or dark_cr > light_cr else CRISP_LIGHT_TEXT

    if interior_bgr.size == 0:
        return fallback_fg

    pixels_rgb = interior_bgr[:, :, ::-1].reshape(-1, 3).astype(np.float32, copy=False)
    if pixels_rgb.shape[0] > 2048:
        step = max(1, pixels_rgb.shape[0] // 2048)
        pixels_rgb = pixels_rgb[::step]

    bg_vec = np.array(bg_rgb, dtype=np.float32)
    diff = pixels_rgb - bg_vec
    dist_sq = 0.299 * diff[:, 0] ** 2 + 0.587 * diff[:, 1] ** 2 + 0.114 * diff[:, 2] ** 2

    n = dist_sq.shape[0]
    k = max(1, min(n, int(round(n * 0.18))))
    if k < n:
        top_idx = np.argpartition(dist_sq, -k)[-k:]
        top_pixels = pixels_rgb[top_idx]
        top_dists = dist_sq[top_idx]
    else:
        top_pixels = pixels_rgb
        top_dists = dist_sq

    max_d = float(np.max(top_dists)) if top_dists.size > 0 else 0.0
    if max_d > 0.0:
        mask = top_dists >= (max_d * 0.30)
        ink = top_pixels[mask] if np.any(mask) else top_pixels
    else:
        ink = top_pixels

    med = np.median(ink, axis=0)
    r, g, b = _clamp_u8(med[0]), _clamp_u8(med[1]), _clamp_u8(med[2])

    # Snap near-white HUD text to crisp pure white to avoid tint jitter
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    c_max = max(r, g, b)
    c_min = min(r, g, b)
    sat = (c_max - c_min) / float(c_max) if c_max > 0 else 0.0
    if luma > 205.0 and sat <= 0.18:
        cand = (255, 255, 255)
    else:
        cand = (r, g, b)

    if contrast_ratio(bg_rgb, cand) >= MIN_HUD_CONTRAST:
        return cand
    return fallback_fg


def classify_block_background(
    image_bgr: np.ndarray | None,
    bbox: BBox,
    offset_x: int = 0,
    offset_y: int = 0,
    ring_px: int = CLASSIFY_RING_PX,
    solid_max_std: float = SOLID_BG_MAX_STD,
) -> tuple[str, float]:
    """Classify a block's background as ``solid_bg`` (menu/tooltip) or ``transparent_hud`` (3D world).

    Measures trimmed RGB standard deviation in the outer 3px ring around ``bbox``:
    - Low variance (std <= solid_max_std) -> ``"solid_bg"`` (uniform panel/tooltip box).
    - High variance (std > solid_max_std) -> ``"transparent_hud"`` (text floating over 3D scene).

    Returns ``(bg_type, std_score)``.
    """
    img = _normalize_bgr(image_bgr)
    if img is None:
        return ("solid_bg", 0.0)

    h, w = img.shape[:2]
    if h < 4 or w < 4:
        return ("solid_bg", 0.0)

    cx1 = max(0, min(w - 1, int(bbox.x) - int(offset_x)))
    cy1 = max(0, min(h - 1, int(bbox.y) - int(offset_y)))
    cx2 = max(cx1 + 1, min(w, int(bbox.x2) - int(offset_x)))
    cy2 = max(cy1 + 1, min(h, int(bbox.y2) - int(offset_y)))

    r = max(2, int(ring_px))
    ox1 = max(0, cx1 - r)
    oy1 = max(0, cy1 - r)
    ox2 = min(w, cx2 + r)
    oy2 = min(h, cy2 + r)

    strips: list[np.ndarray] = []
    if oy1 < cy1 and ox1 < ox2:
        strips.append(img[oy1:cy1, ox1:ox2].reshape(-1, 3))
    if cy2 < oy2 and ox1 < ox2:
        strips.append(img[cy2:oy2, ox1:ox2].reshape(-1, 3))
    if ox1 < cx1 and cy1 < cy2:
        strips.append(img[cy1:cy2, ox1:cx1].reshape(-1, 3))
    if cx2 < ox2 and cy1 < cy2:
        strips.append(img[cy1:cy2, cx2:ox2].reshape(-1, 3))

    if not strips:
        return ("solid_bg", 0.0)

    ring_rgb = np.concatenate(strips, axis=0)[:, ::-1].astype(np.float32, copy=False)
    if ring_rgb.shape[0] < 8:
        return ("solid_bg", 0.0)

    # Trim extreme 10% outlier pixels (e.g., 1px glow or corner border) before measuring spread
    luma = 0.299 * ring_rgb[:, 0] + 0.587 * ring_rgb[:, 1] + 0.114 * ring_rgb[:, 2]
    order = np.argsort(luma)
    lo = int(len(order) * 0.10)
    hi = max(lo + 4, int(len(order) * 0.90))
    trimmed = ring_rgb[order[lo:hi]]
    std_score = float(np.mean(np.std(trimmed, axis=0)))

    bg_type = "solid_bg" if std_score <= float(solid_max_std) else "transparent_hud"
    return (bg_type, std_score)


def detect_panel_bounds(
    image_bgr: np.ndarray | None,
    bbox: BBox,
    bg_rgb: tuple[int, int, int],
    offset_x: int = 0,
    offset_y: int = 0,
    color_tol: float = PANEL_COLOR_TOL,
    max_scan_px: int = PANEL_MAX_SCAN_PX,
) -> BBox | None:
    """Scan outward (left/right/top/bottom) from ``bbox`` to find the inner walls of a solid UI panel.

    Scans along probe lines positioned just above/below or left/right of the text (using median color
    across multiple y/x samples so isolated text pixels don't prematurely stop the scan).
    Stops when color deviates from ``bg_rgb`` by more than ``color_tol`` for 3 consecutive pixels.

    Returns inner panel ``BBox`` in physical screen coordinates, or ``None`` if no valid panel is found.
    """
    img = _normalize_bgr(image_bgr)
    if img is None:
        return None

    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return None

    lx1 = max(0, min(w - 1, int(bbox.x) - int(offset_x)))
    ly1 = max(0, min(h - 1, int(bbox.y) - int(offset_y)))
    lx2 = max(lx1 + 1, min(w, int(bbox.x2) - int(offset_x)))
    ly2 = max(ly1 + 1, min(h, int(bbox.y2) - int(offset_y)))

    bg_vec = np.array([bg_rgb[2], bg_rgb[1], bg_rgb[0]], dtype=np.float32)  # BGR order
    tol_sq = float(color_tol) ** 2

    def _dist_sq_vec(bgr_pixels: np.ndarray) -> np.ndarray:
        diff = bgr_pixels.astype(np.float32, copy=False) - bg_vec
        return 0.114 * diff[:, 0] ** 2 + 0.587 * diff[:, 1] ** 2 + 0.299 * diff[:, 2] ** 2

    def _matches_panel(bgr_pixels: np.ndarray) -> bool:
        if bgr_pixels.shape[0] == 0:
            return False
        # Require at least 60% of sample points on the probe line to match the panel bg color
        # (tolerates adjacent text lines inside the same panel while stopping cleanly at panel borders!)
        d_sq = _dist_sq_vec(bgr_pixels)
        return float(np.mean(d_sq <= tol_sq)) >= 0.55

    # Vertical probe coordinates for scanning left & right (include 2px above, 2px below, plus interior slices)
    probe_ys_list = [
        max(0, ly1 - 2),
        min(h - 1, ly2 + 1),
        ly1 + max(0, (ly2 - ly1) // 4),
        ly1 + max(0, (ly2 - ly1) // 2),
        ly1 + max(0, (3 * (ly2 - ly1)) // 4),
    ]
    probe_ys = np.unique(np.clip(probe_ys_list, 0, h - 1))

    # 1. Scan LEFT from lx1
    left_edge = lx1
    miss_run = 0
    scan_min_x = max(0, lx1 - int(max_scan_px))
    for x in range(lx1 - 1, scan_min_x - 1, -1):
        col = img[probe_ys, x]
        if _matches_panel(col):
            left_edge = x
            miss_run = 0
        else:
            miss_run += 1
            if miss_run >= PANEL_BORDER_CONFIRM_PX:
                break

    # 2. Scan RIGHT from lx2
    right_edge = lx2
    miss_run = 0
    scan_max_x = min(w, lx2 + int(max_scan_px))
    for x in range(lx2, scan_max_x):
        col = img[probe_ys, x]
        if _matches_panel(col):
            right_edge = x + 1
            miss_run = 0
        else:
            miss_run += 1
            if miss_run >= PANEL_BORDER_CONFIRM_PX:
                break

    # Horizontal probe coordinates for scanning up & down (sample across the panel width near edges & middle)
    span_w = max(1, right_edge - left_edge)
    probe_xs = np.unique(
        np.clip(
            [
                left_edge + 2,
                right_edge - 3,
                lx1,
                min(w - 1, lx2 - 1),
                left_edge + span_w // 3,
                left_edge + (2 * span_w) // 3,
            ],
            0,
            w - 1,
        )
    )

    # 3. Scan UP from ly1
    top_edge = ly1
    miss_run = 0
    scan_min_y = max(0, ly1 - int(max_scan_px))
    for y in range(ly1 - 1, scan_min_y - 1, -1):
        row = img[y, probe_xs]
        if _matches_panel(row):
            top_edge = y
            miss_run = 0
        else:
            miss_run += 1
            if miss_run >= PANEL_BORDER_CONFIRM_PX:
                break

    # 4. Scan DOWN from ly2
    bottom_edge = ly2
    miss_run = 0
    scan_max_y = min(h, ly2 + int(max_scan_px))
    for y in range(ly2, scan_max_y):
        row = img[y, probe_xs]
        if _matches_panel(row):
            bottom_edge = y + 1
            miss_run = 0
        else:
            miss_run += 1
            if miss_run >= PANEL_BORDER_CONFIRM_PX:
                break

    panel_w = right_edge - left_edge
    panel_h = bottom_edge - top_edge
    if panel_w < (lx2 - lx1) or panel_h < (ly2 - ly1):
        return None

    return BBox(
        x=int(offset_x) + int(left_edge),
        y=int(offset_y) + int(top_edge),
        w=max(1, int(panel_w)),
        h=max(1, int(panel_h)),
    )
