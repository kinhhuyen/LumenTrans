from __future__ import annotations

import re
from statistics import median
from typing import Any

from color_sampler import sample_bg_color
from models import BBox, OCRLine, SourceLang, TextBlock

_LATIN_OR_DIGIT_END_RE = re.compile(r"[A-Za-z0-9]$")
_LATIN_OR_DIGIT_START_RE = re.compile(r"^[A-Za-z0-9]")
_ASCII_PUNCT_END_RE = re.compile(r"[,.;:!?]$")
_EN_HYPHEN_END_RE = re.compile(r"[A-Za-z]-$")
_EN_DOUBLE_HYPHEN_END_RE = re.compile(r"--$")
_EN_LOWER_START_RE = re.compile(r"^[a-z]")

# Strict merging constraints to prevent merging headings/address bars into unrelated blocks.
MAX_HEIGHT_RATIO = 1.35
MIN_HORIZONTAL_OVERLAP_RATIO = 0.30
MAX_BG_COLOR_DIFF = 45.0


def _height_ratio(h1: float, h2: float) -> float:
    lo = max(1.0, min(h1, h2))
    hi = max(1.0, max(h1, h2))
    return hi / lo


def _bg_color_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    """Compute perceptually weighted Euclidean RGB distance in [0, 255]."""
    dr = float(c1[0] - c2[0])
    dg = float(c1[1] - c2[1])
    db = float(c1[2] - c2[2])
    return (0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db) ** 0.5


def _vertical_overlap(a: BBox, b: BBox) -> int:
    return min(a.y2, b.y2) - max(a.y, b.y)


def _horizontal_overlap(a: BBox, b: BBox) -> int:
    return min(a.x2, b.x2) - max(a.x, b.x)


def _is_same_row(a: BBox, b: BBox) -> bool:
    min_h = max(1, min(a.h, b.h))
    v_ov = _vertical_overlap(a, b)
    if v_ov >= 0.5 * min_h:
        return True
    avg_h = (a.h + b.h) / 2.0
    a_cy = a.y + a.h / 2.0
    b_cy = b.y + b.h / 2.0
    return abs(a_cy - b_cy) <= 0.35 * avg_h


def _horizontal_gap(a: BBox, b: BBox) -> int:
    if a.x <= b.x:
        return b.x - a.x2
    return a.x - b.x2


def _same_row_compatible(a: BBox, b: BBox) -> bool:
    if not _is_same_row(a, b):
        return False
    avg_h = (a.h + b.h) / 2.0
    h_gap = _horizontal_gap(a, b)
    return -0.35 * avg_h <= h_gap <= 0.85 * avg_h


def _stacked_compatible(upper: BBox, lower: BBox) -> tuple[bool, float]:
    """Check if ``lower`` is a valid next-line continuation directly below ``upper``.

    Enforces:
    - Vertical gap in [-0.35 * avg_h, 0.7 * avg_h)
    - Strict horizontal overlap >= 30% of the narrower line's width

    Returns ``(is_compatible, match_cost)`` where lower cost means a stronger match.
    """
    avg_h = (upper.h + lower.h) / 2.0
    v_gap = lower.y - upper.y2
    if v_gap < -0.35 * avg_h or v_gap >= 0.7 * avg_h:
        return (False, float("inf"))

    ov_x = _horizontal_overlap(upper, lower)
    if ov_x <= 0:
        return (False, float("inf"))

    min_w = max(1, min(upper.w, lower.w))
    ov_ratio = ov_x / float(min_w)
    if ov_ratio < MIN_HORIZONTAL_OVERLAP_RATIO:
        return (False, float("inf"))

    left_diff = abs(upper.x - lower.x)
    right_diff = abs(upper.x2 - lower.x2)
    center_diff = abs((upper.x + upper.w / 2.0) - (lower.x + lower.w / 2.0))

    # Prefer closer vertical spacing, stronger overlap, and tighter alignment.
    align_bonus = min(left_diff, center_diff, right_diff) / max(1.0, avg_h)
    cost = max(0.0, v_gap) / max(1.0, avg_h) + 0.35 * align_bonus - 0.5 * min(1.0, max(0.0, ov_ratio))
    return (True, cost)


def _union_bbox(lines: list[OCRLine]) -> BBox:
    x1 = min(line.bbox.x for line in lines)
    y1 = min(line.bbox.y for line in lines)
    x2 = max(line.bbox.x2 for line in lines)
    y2 = max(line.bbox.y2 for line in lines)
    return BBox(x=x1, y=y1, w=max(1, x2 - x1), h=max(1, y2 - y1))


def _sort_block_lines(lines: list[OCRLine]) -> list[OCRLine]:
    """Order lines in reading order: visual rows top-to-bottom, left-to-right within each row."""
    if len(lines) <= 1:
        return list(lines)

    by_cy = sorted(lines, key=lambda ln: (ln.bbox.y + ln.bbox.h / 2.0, ln.bbox.x))
    rows: list[list[OCRLine]] = []
    row_centers: list[float] = []
    row_heights: list[float] = []

    for line in by_cy:
        cy = line.bbox.y + line.bbox.h / 2.0
        placed = False
        if rows:
            avg_h = (row_heights[-1] + line.bbox.h) / 2.0
            if abs(cy - row_centers[-1]) <= 0.5 * avg_h:
                rows[-1].append(line)
                n = len(rows[-1])
                row_centers[-1] = sum(item.bbox.y + item.bbox.h / 2.0 for item in rows[-1]) / n
                row_heights[-1] = sum(item.bbox.h for item in rows[-1]) / n
                placed = True
        if not placed:
            rows.append([line])
            row_centers.append(cy)
            row_heights.append(float(line.bbox.h))

    ordered: list[OCRLine] = []
    for row in rows:
        row.sort(key=lambda ln: ln.bbox.x)
        ordered.extend(row)
    return ordered


def _join_texts(ordered_lines: list[OCRLine], lang: SourceLang) -> str:
    """Join ordered OCR line texts using language-appropriate spacing rules."""
    parts = [line.text.strip() for line in ordered_lines if line.text and line.text.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]

    if lang == SourceLang.EN:
        acc = parts[0]
        for nxt in parts[1:]:
            if (
                _EN_HYPHEN_END_RE.search(acc)
                and not _EN_DOUBLE_HYPHEN_END_RE.search(acc)
                and _EN_LOWER_START_RE.match(nxt)
            ):
                acc = acc[:-1] + nxt
            else:
                acc = f"{acc} {nxt}"
        return acc

    # ZH / JA: join directly unless a Latin/digit boundary needs a space.
    acc = parts[0]
    for nxt in parts[1:]:
        needs_space = (
            (_LATIN_OR_DIGIT_END_RE.search(acc) is not None and _LATIN_OR_DIGIT_START_RE.match(nxt) is not None)
            or (_ASCII_PUNCT_END_RE.search(acc) is not None and _LATIN_OR_DIGIT_START_RE.match(nxt) is not None)
        )
        if needs_space:
            acc = f"{acc} {nxt}"
        else:
            acc = f"{acc}{nxt}"
    return acc


class _BlockCluster:
    __slots__ = ("lines", "heights", "bg_colors")

    def __init__(self, first_line: OCRLine, bg_color: tuple[int, int, int] | None = None) -> None:
        self.lines: list[OCRLine] = [first_line]
        self.heights: list[int] = [max(1, first_line.bbox.h)]
        self.bg_colors: list[tuple[int, int, int]] = [bg_color] if bg_color is not None else []

    @property
    def median_height(self) -> float:
        return float(median(self.heights))

    @property
    def mean_bg_color(self) -> tuple[int, int, int] | None:
        if not self.bg_colors:
            return None
        n = len(self.bg_colors)
        r = int(round(sum(c[0] for c in self.bg_colors) / n))
        g = int(round(sum(c[1] for c in self.bg_colors) / n))
        b = int(round(sum(c[2] for c in self.bg_colors) / n))
        return (r, g, b)

    def add(self, line: OCRLine, bg_color: tuple[int, int, int] | None = None) -> None:
        self.lines.append(line)
        self.heights.append(max(1, line.bbox.h))
        if bg_color is not None:
            self.bg_colors.append(bg_color)


def merge_ocr_lines(
    lines: list[OCRLine],
    lang: SourceLang = SourceLang.ZH,
    *,
    image_bgr: Any = None,
    offset_x: int = 0,
    offset_y: int = 0,
    max_bg_color_diff: float = MAX_BG_COLOR_DIFF,
) -> list[TextBlock]:
    """Merge nearby ``OCRLine`` items into logical paragraphs / UI ``TextBlock`` groups.

    Strict rules:
    - Never merge two lines whose heights differ by more than 35% (height ratio <= 1.35)
      against both the matched line and the block's median line height.
    - When ``image_bgr`` is supplied, never merge two lines whose sampled background colors
      differ by more than ``max_bg_color_diff`` (prevents merging headers/bars into images/cards).
    - Vertical stacking requires vertical gap < 0.7 * avg_line_height AND at least 30%
      horizontal overlap relative to the narrower line.
    - Adjacent same-row fragments (horizontal gap <= 0.85 * avg_line_height) merge into
      the same block, while separated columns on the same row are strictly kept apart.
    """
    valid_lines = [ln for ln in lines if ln.text and ln.text.strip()]
    if not valid_lines:
        return []

    lang_enum = SourceLang.from_value(lang)
    sorted_input = sorted(valid_lines, key=lambda ln: (ln.bbox.y, ln.bbox.x))

    line_bg_map: dict[int, tuple[int, int, int]] = {}
    if image_bgr is not None:
        for ln in sorted_input:
            line_bg_map[id(ln)] = sample_bg_color(
                image_bgr,
                ln.bbox,
                offset_x=offset_x,
                offset_y=offset_y,
            )

    bg_limit = float(max_bg_color_diff)
    clusters: list[_BlockCluster] = []

    for line in sorted_input:
        line_bg = line_bg_map.get(id(line))
        best_cluster: _BlockCluster | None = None
        best_cost = float("inf")

        for cluster in clusters:
            # 1. Keep font size strictly within 35% across the cluster.
            if _height_ratio(line.bbox.h, cluster.median_height) > MAX_HEIGHT_RATIO:
                continue

            # 2. Prevent merging across sharply different background colors.
            cluster_bg = cluster.mean_bg_color
            if line_bg is not None and cluster_bg is not None:
                if _bg_color_distance(line_bg, cluster_bg) > bg_limit:
                    continue

            # Guard against bridging separate columns: if the cluster already has a line
            # on the same visual row that is horizontally separated from this line, skip it.
            same_row_conflict = False
            same_row_match = False
            same_row_cost = float("inf")

            for existing in cluster.lines:
                if _is_same_row(existing.bbox, line.bbox):
                    existing_bg = line_bg_map.get(id(existing))
                    bg_ok = (
                        line_bg is None
                        or existing_bg is None
                        or _bg_color_distance(line_bg, existing_bg) <= bg_limit
                    )
                    if (
                        bg_ok
                        and _height_ratio(existing.bbox.h, line.bbox.h) <= MAX_HEIGHT_RATIO
                        and _same_row_compatible(existing.bbox, line.bbox)
                    ):
                        same_row_match = True
                        avg_h = (existing.bbox.h + line.bbox.h) / 2.0
                        cost = max(0.0, _horizontal_gap(existing.bbox, line.bbox)) / max(1.0, avg_h) - 1.0
                        if cost < same_row_cost:
                            same_row_cost = cost
                    else:
                        same_row_conflict = True

            if same_row_conflict and not same_row_match:
                continue

            if same_row_match:
                if same_row_cost < best_cost:
                    best_cost = same_row_cost
                    best_cluster = cluster
                continue

            # Otherwise test vertical continuation against the bottom-most lines of the cluster.
            max_y2 = max(item.bbox.y2 for item in cluster.lines)
            for existing in cluster.lines:
                if existing.bbox.y2 < max_y2 - 0.6 * cluster.median_height:
                    continue
                if _height_ratio(existing.bbox.h, line.bbox.h) > MAX_HEIGHT_RATIO:
                    continue
                existing_bg = line_bg_map.get(id(existing))
                if line_bg is not None and existing_bg is not None:
                    if _bg_color_distance(line_bg, existing_bg) > bg_limit:
                        continue
                ok, cost = _stacked_compatible(existing.bbox, line.bbox)
                if ok and cost < best_cost:
                    best_cost = cost
                    best_cluster = cluster

        if best_cluster is not None:
            best_cluster.add(line, bg_color=line_bg)
        else:
            clusters.append(_BlockCluster(line, bg_color=line_bg))

    raw_blocks: list[tuple[BBox, str, int]] = []
    for cluster in clusters:
        ordered = _sort_block_lines(cluster.lines)
        text = _join_texts(ordered, lang_enum)
        if not text:
            continue
        bbox = _union_bbox(ordered)
        raw_blocks.append((bbox, text, len(ordered)))

    raw_blocks.sort(key=lambda item: (item[0].y, item[0].x))

    return [
        TextBlock(id=idx, text=text, bbox=bbox, line_count=line_count)
        for idx, (bbox, text, line_count) in enumerate(raw_blocks)
    ]
