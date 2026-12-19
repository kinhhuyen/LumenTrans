from __future__ import annotations

import numpy as np

from models import BBox, TextBlock

CRISP_DARK_TEXT: tuple[int, int, int] = (18, 23, 34)
CRISP_LIGHT_TEXT: tuple[int, int, int] = (248, 250, 252)
DEFAULT_BG_COLOR: tuple[int, int, int] = (255, 255, 255)
DEFAULT_FG_COLOR: tuple[int, int, int] = CRISP_DARK_TEXT

MIN_WCAG_CONTRAST: float = 4.5
OUTER_RING_PX: int = 3
MAX_INTERIOR_SAMPLES: int = 4096
TOP_CONTRAST_RATIO: float = 0.20
NEAR_WHITE_LUMA_THRESHOLD: float = 210.0
NEAR_WHITE_MAX_SATURATION: float = 0.18


def _stabilize_foreground_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Snap near-white low-saturation ink colors to pure #FFFFFF to prevent film tint flicker."""
    r, g, b = rgb
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    c_max = max(r, g, b)
    c_min = min(r, g, b)
    saturation = (c_max - c_min) / float(c_max) if c_max > 0 else 0.0
    if luma > NEAR_WHITE_LUMA_THRESHOLD and saturation <= NEAR_WHITE_MAX_SATURATION:
        return (255, 255, 255)
    return rgb


def _clamp_u8(value: float) -> int:
    return max(0, min(255, int(round(value))))


def _srgb_channel_to_linear(channel_u8: int) -> float:
    s = channel_u8 / 255.0
    if s <= 0.04045:
        return s / 12.92
    return ((s + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    """Compute WCAG 2.1 relative luminance for an sRGB 8-bit color."""
    r, g, b = rgb
    return (
        0.2126 * _srgb_channel_to_linear(r)
        + 0.7152 * _srgb_channel_to_linear(g)
        + 0.0722 * _srgb_channel_to_linear(b)
    )


def contrast_ratio(rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]) -> float:
    """Compute WCAG 2.1 contrast ratio between two sRGB 8-bit colors (range 1..21)."""
    l1 = relative_luminance(rgb1)
    l2 = relative_luminance(rgb2)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _normalize_bgr_image(image_bgr: np.ndarray | None) -> np.ndarray | None:
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        return None
    if image_bgr.ndim == 2:
        return np.repeat(image_bgr[:, :, None], 3, axis=2)
    if image_bgr.ndim == 3 and image_bgr.shape[2] >= 3:
        return image_bgr[:, :, :3]
    return None


def _sample_outer_ring_bgr(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    ring: int = OUTER_RING_PX,
) -> np.ndarray:
    """Collect pixels from a 2-3px ring immediately outside [x1:x2, y1:y2]."""
    h, w = img.shape[:2]
    ox1 = max(0, x1 - ring)
    oy1 = max(0, y1 - ring)
    ox2 = min(w, x2 + ring)
    oy2 = min(h, y2 + ring)

    strips: list[np.ndarray] = []
    if oy1 < y1 and ox1 < ox2:
        strips.append(img[oy1:y1, ox1:ox2].reshape(-1, 3))
    if y2 < oy2 and ox1 < ox2:
        strips.append(img[y2:oy2, ox1:ox2].reshape(-1, 3))
    if ox1 < x1 and y1 < y2:
        strips.append(img[y1:y2, ox1:x1].reshape(-1, 3))
    if x2 < ox2 and y1 < y2:
        strips.append(img[y1:y2, x2:ox2].reshape(-1, 3))

    if strips:
        ring_pixels = np.concatenate(strips, axis=0)
        if ring_pixels.shape[0] > 0:
            return ring_pixels

    # Fallback: sample border pixels of the clamped bbox when bbox touches all edges.
    interior = img[y1:y2, x1:x2]
    ih, iw = interior.shape[:2]
    if ih == 0 or iw == 0:
        return np.empty((0, 3), dtype=img.dtype)
    if ih <= 2 or iw <= 2:
        return interior.reshape(-1, 3)

    border_strips = [
        interior[0, :].reshape(-1, 3),
        interior[-1, :].reshape(-1, 3),
        interior[1:-1, 0].reshape(-1, 3),
        interior[1:-1, -1].reshape(-1, 3),
    ]
    return np.concatenate(border_strips, axis=0)


def _sample_foreground_rgb(
    interior_bgr: np.ndarray,
    bg_rgb: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Detect text color from interior pixels farthest from bg_rgb, enforcing high WCAG contrast."""
    bg_lum = relative_luminance(bg_rgb)
    dark_cr = contrast_ratio(bg_rgb, CRISP_DARK_TEXT)
    light_cr = contrast_ratio(bg_rgb, CRISP_LIGHT_TEXT)
    fallback_fg = CRISP_DARK_TEXT if (dark_cr >= light_cr and bg_lum > 0.179) or dark_cr > light_cr else CRISP_LIGHT_TEXT

    if interior_bgr.size == 0:
        return fallback_fg

    ih, iw = interior_bgr.shape[:2]
    total = ih * iw
    if total > MAX_INTERIOR_SAMPLES:
        step = max(1, int((total / MAX_INTERIOR_SAMPLES) ** 0.5))
        sampled_bgr = interior_bgr[::step, ::step]
    else:
        sampled_bgr = interior_bgr

    pixels_rgb = sampled_bgr[:, :, ::-1].reshape(-1, 3).astype(np.float32, copy=False)
    if pixels_rgb.shape[0] == 0:
        return fallback_fg

    bg_vec = np.array(bg_rgb, dtype=np.float32)
    diff = pixels_rgb - bg_vec
    # Perceptually weighted squared RGB distance to separate text strokes from background
    dist_sq = (
        0.299 * diff[:, 0] * diff[:, 0]
        + 0.587 * diff[:, 1] * diff[:, 1]
        + 0.114 * diff[:, 2] * diff[:, 2]
    )

    n = dist_sq.shape[0]
    k = max(1, min(n, int(round(n * TOP_CONTRAST_RATIO))))
    if k < n:
        top_idx = np.argpartition(dist_sq, -k)[-k:]
        top_dists = dist_sq[top_idx]
        top_pixels = pixels_rgb[top_idx]
    else:
        top_dists = dist_sq
        top_pixels = pixels_rgb

    # Exclude background pixels that spill into the top-20% slice on thin-stroke subtitles.
    max_dist_sq = float(np.max(top_dists)) if top_dists.size > 0 else 0.0
    if max_dist_sq > 0.0:
        ink_mask = top_dists >= (max_dist_sq * 0.25)
        far_pixels = top_pixels[ink_mask] if np.any(ink_mask) else top_pixels
    else:
        far_pixels = top_pixels

    med_fg = np.median(far_pixels, axis=0)
    candidate_fg = _stabilize_foreground_rgb(
        (_clamp_u8(med_fg[0]), _clamp_u8(med_fg[1]), _clamp_u8(med_fg[2]))
    )

    if contrast_ratio(bg_rgb, candidate_fg) >= MIN_WCAG_CONTRAST:
        return candidate_fg
    return fallback_fg


def sample_bg_color(
    image_bgr: np.ndarray,
    bbox: BBox,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, int]:
    """Sample only the background RGB color around a bounding box (fast path for merging)."""
    img = _normalize_bgr_image(image_bgr)
    if img is None:
        return DEFAULT_BG_COLOR

    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return DEFAULT_BG_COLOR

    local_x1 = int(bbox.x) - int(offset_x)
    local_y1 = int(bbox.y) - int(offset_y)
    local_x2 = int(bbox.x2) - int(offset_x)
    local_y2 = int(bbox.y2) - int(offset_y)

    cx1 = max(0, min(w - 1, local_x1))
    cy1 = max(0, min(h - 1, local_y1))
    cx2 = max(cx1 + 1, min(w, local_x2))
    cy2 = max(cy1 + 1, min(h, local_y2))

    ring_bgr = _sample_outer_ring_bgr(img, cx1, cy1, cx2, cy2, ring=OUTER_RING_PX)
    if ring_bgr.shape[0] == 0:
        return DEFAULT_BG_COLOR

    ring_rgb = ring_bgr[:, ::-1]
    med_bg = np.median(ring_rgb, axis=0)
    return (_clamp_u8(med_bg[0]), _clamp_u8(med_bg[1]), _clamp_u8(med_bg[2]))


def sample_block_colors(
    image_bgr: np.ndarray,
    bbox: BBox,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Sample background and high-contrast foreground RGB colors for a text block.

    Args:
        image_bgr: Captured BGR uint8 image array of shape (H, W, 3).
        bbox: Bounding box in physical screen coordinates.
        offset_x: Physical X origin of image_bgr on screen.
        offset_y: Physical Y origin of image_bgr on screen.

    Returns:
        (bg_color_rgb, fg_color_rgb) as 3-tuples of ints in 0..255.
    """
    img = _normalize_bgr_image(image_bgr)
    if img is None:
        return (DEFAULT_BG_COLOR, DEFAULT_FG_COLOR)

    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return (DEFAULT_BG_COLOR, DEFAULT_FG_COLOR)

    local_x1 = int(bbox.x) - int(offset_x)
    local_y1 = int(bbox.y) - int(offset_y)
    local_x2 = int(bbox.x2) - int(offset_x)
    local_y2 = int(bbox.y2) - int(offset_y)

    # Clamp to valid image bounds while ensuring a non-empty slice [x1:x2, y1:y2]
    cx1 = max(0, min(w - 1, local_x1))
    cy1 = max(0, min(h - 1, local_y1))
    cx2 = max(cx1 + 1, min(w, local_x2))
    cy2 = max(cy1 + 1, min(h, local_y2))

    ring_bgr = _sample_outer_ring_bgr(img, cx1, cy1, cx2, cy2, ring=OUTER_RING_PX)
    if ring_bgr.shape[0] == 0:
        return (DEFAULT_BG_COLOR, DEFAULT_FG_COLOR)

    ring_rgb = ring_bgr[:, ::-1]
    med_bg = np.median(ring_rgb, axis=0)
    bg_rgb = (_clamp_u8(med_bg[0]), _clamp_u8(med_bg[1]), _clamp_u8(med_bg[2]))

    interior_bgr = img[cy1:cy2, cx1:cx2]
    fg_rgb = _sample_foreground_rgb(interior_bgr, bg_rgb)
    return (bg_rgb, fg_rgb)


def enrich_blocks_with_colors(
    image_bgr: np.ndarray,
    blocks: list[TextBlock],
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[TextBlock]:
    """Update each TextBlock's bg_color and fg_color in-place and return the list."""
    if not blocks:
        return blocks

    for block in blocks:
        bg_rgb, fg_rgb = sample_block_colors(
            image_bgr=image_bgr,
            bbox=block.bbox,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        block.bg_color = bg_rgb
        block.fg_color = fg_rgb
    return blocks
