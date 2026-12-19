from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from models import BBox, OCRLine, SourceLang, TextBlock
from strategies.game_mode.color_sampler import sample_hud_edge_colors

# Horizontal-only HUD merge thresholds
MAX_ROW_Y_DIFF_RATIO = 0.30   # |cy1 - cy2| < 30% of average line height
MAX_ROW_H_GAP_RATIO = 1.50    # horizontal gap < 1.5x average line height
MIN_ROW_H_GAP_RATIO = -0.35   # tolerate slight OCR overlap on same line
MAX_HEIGHT_RATIO = 1.40       # prevent merging wildly different font sizes

# Paragraph / Tooltip vertical grouping thresholds (strictly prose-only, NEVER merges vertical list items)
PARA_MAX_LEFT_DIFF_RATIO = 1.00   # |x1 - x2| <= 1.0 * avg_h (tolerates slight OCR left drift)
PARA_MAX_HEIGHT_RATIO = 1.25      # font size within +-25%
PARA_MIN_V_GAP_RATIO = -0.25      # tolerate tiny vertical overlap
PARA_MAX_V_GAP_RATIO = 0.70       # line spacing up to 0.7 * avg_h (captures Journal descriptions)
PARA_MAX_BG_COLOR_DIFF = 45.0     # same tooltip/panel background color (weighted RGB distance)
PROSE_MIN_WORDS = 5               # non-final prose line >= 5 words OR >= 260px wide
PROSE_MIN_WIDTH_PX = 260
PROSE_MIN_CJK_CHARS = 12
_PROSE_PUNCT_RE = re.compile(r"[.,;?!:。，；？！]")
_TITLE_WORD_SKIP = frozenset({"of", "the", "and", "in", "on", "to", "for", "a", "an", "with", "at", "by", "or"})

# Right-alignment column detection thresholds
RIGHT_ALIGN_TOLERANCE_RATIO = 0.65  # right edges within 0.65 * avg_h count as aligned column
BUTTON_PROXIMITY_RATIO = 3.2        # button within 3.2 * h horizontally on same row

# Known standalone hardware gamepad / keyboard keycap tokens ONLY (case-insensitive).
# Deliberately excludes real UI words/headings like MENU, VIEW, BACK, OPTIONS, SHARE, UP/DOWN/LEFT/RIGHT,
# STUDY, TRANSFER, COSINESS, ALREADY UNLOCKED, etc.
_GAMEPAD_TOKENS: frozenset[str] = frozenset({
    "LT", "RT", "LB", "RB", "LS", "RS",
    "L1", "L2", "L3", "R1", "R2", "R3",
    "ZL", "ZR", "SL", "SR",
    "LMB", "RMB", "MMB",
    "ESC", "TAB", "ALT", "CTRL", "SHIFT", "CAPS", "DEL", "INS", "PGUP", "PGDN",
    "SPACE", "ENTER", "DPAD", "D-PAD",
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
})

# Bracketed button hints like [E], (B), <LT>, [RT]
_BRACKET_STRIP_RE = re.compile(r"^[\[\(\{<]+|[\]\)\}>]+$")
# Pure punctuation / arrow / icon glyphs without real words
_SYMBOL_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
# CJK characters (single CJK char CAN be a meaningful word/verb like "走", "開", "打")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")

_EN_HYPHEN_END_RE = re.compile(r"[A-Za-z]-$")
_EN_DOUBLE_HYPHEN_END_RE = re.compile(r"--$")
_EN_LOWER_START_RE = re.compile(r"^[a-z]")
_LATIN_OR_DIGIT_END_RE = re.compile(r"[A-Za-z0-9]$")
_LATIN_OR_DIGIT_START_RE = re.compile(r"^[A-Za-z0-9]")


@dataclass
class HUDLineGroup:
    """HUD TextBlock plus layout hints (single-line HUD vs multi-line tooltip paragraph)."""

    block: TextBlock
    align: str = "left"          # "left" | "right"
    expand_dir: str = "right"    # "right" | "left" | "none"
    max_expand_left_px: int = 0
    max_expand_right_px: int = 0
    is_paragraph: bool = False
    avg_line_height: int = 0


def is_gamepad_or_button_icon(line: OCRLine) -> bool:
    """Return True if an OCRLine represents a standalone gamepad/hotkey badge that must be protected.

    Protects:
    - Known gamepad/hotkey symbols: LT, RT, LB, RB, LS, RS, L1-L3, R1-R3, LMB/RMB, etc.
    - Single ASCII alphanumeric characters (A, B, X, Y, E, F, Q, 1..9, ...) especially in small/square boxes.
    - Pure symbol/punctuation glyphs (arrows, '+'/'-' badges, etc.).
    """
    raw = str(line.text or "").strip()
    if not raw:
        return True

    stripped = _BRACKET_STRIP_RE.sub("", raw).strip()
    if not stripped:
        return True

    if _SYMBOL_ONLY_RE.match(stripped):
        return True

    upper = stripped.upper()
    if upper in _GAMEPAD_TOKENS:
        return True

    # Single Latin letter or digit (e.g. A, B, X, Y, E, F, Q, 1..9)
    if len(stripped) == 1 and not _CJK_RE.search(stripped):
        # Almost always a button prompt (square/small badge or standalone key cap)
        aspect = float(line.bbox.w) / max(1.0, float(line.bbox.h))
        if aspect <= 2.4 or stripped.isalnum():
            return True

    # 2-char alphanumeric hotkey in a compact/square-ish badge like "L3", "R2", "M1", "B1", "X2"
    if len(stripped) == 2 and not _CJK_RE.search(stripped):
        aspect = float(line.bbox.w) / max(1.0, float(line.bbox.h))
        if aspect <= 1.8 and (stripped[0].isalpha() and stripped[1].isdigit()):
            return True

    return False


def _height_ratio(h1: float, h2: float) -> float:
    lo = max(1.0, min(h1, h2))
    hi = max(1.0, max(h1, h2))
    return hi / lo


def _same_horizontal_line(a: BBox, b: BBox) -> bool:
    """True iff two boxes lie on the same horizontal row and within 1.5x height gap."""
    if _height_ratio(a.h, b.h) > MAX_HEIGHT_RATIO:
        return False

    avg_h = (a.h + b.h) / 2.0
    cy_a = a.y + a.h / 2.0
    cy_b = b.y + b.h / 2.0
    if abs(cy_a - cy_b) >= MAX_ROW_Y_DIFF_RATIO * avg_h:
        return False

    if a.x <= b.x:
        h_gap = b.x - a.x2
    else:
        h_gap = a.x - b.x2

    return (MIN_ROW_H_GAP_RATIO * avg_h) <= h_gap < (MAX_ROW_H_GAP_RATIO * avg_h)


def _union_bbox(lines: list[OCRLine]) -> BBox:
    x1 = min(ln.bbox.x for ln in lines)
    y1 = min(ln.bbox.y for ln in lines)
    x2 = max(ln.bbox.x2 for ln in lines)
    y2 = max(ln.bbox.y2 for ln in lines)
    return BBox(x=x1, y=y1, w=max(1, x2 - x1), h=max(1, y2 - y1))


def _join_row_texts(lines: list[OCRLine], lang: SourceLang) -> str:
    ordered = sorted(lines, key=lambda ln: ln.bbox.x)
    parts = [ln.text.strip() for ln in ordered if ln.text and ln.text.strip()]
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

    acc = parts[0]
    for nxt in parts[1:]:
        if _LATIN_OR_DIGIT_END_RE.search(acc) and _LATIN_OR_DIGIT_START_RE.match(nxt):
            acc = f"{acc} {nxt}"
        else:
            acc = f"{acc}{nxt}"
    return acc


def _rows_overlap_vertically(a: BBox, b: BBox) -> bool:
    ov = min(a.y2, b.y2) - max(a.y, b.y)
    if ov > 0:
        return True
    avg_h = (a.h + b.h) / 2.0
    cy_a = a.y + a.h / 2.0
    cy_b = b.y + b.h / 2.0
    return abs(cy_a - cy_b) <= 0.65 * avg_h


def _bg_color_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    dr = float(c1[0] - c2[0])
    dg = float(c1[1] - c2[1])
    db = float(c1[2] - c2[2])
    return (0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db) ** 0.5


def _has_adjacent_button(bbox: BBox, button_bboxes: list[BBox]) -> bool:
    """True if any protected gamepad/hotkey button icon sits immediately left or right on the same row."""
    if not button_bboxes:
        return False
    max_prox = max(36.0, bbox.h * BUTTON_PROXIMITY_RATIO)
    for btn in button_bboxes:
        if not _rows_overlap_vertically(btn, bbox):
            continue
        if 0 <= (btn.x - bbox.x2) <= max_prox or 0 <= (bbox.x - btn.x2) <= max_prox:
            return True
    return False


def _join_paragraph_texts(texts: list[str], lang: SourceLang) -> str:
    parts = [t.strip() for t in texts if t and t.strip()]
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
    acc = parts[0]
    for nxt in parts[1:]:
        if _LATIN_OR_DIGIT_END_RE.search(acc) and _LATIN_OR_DIGIT_START_RE.match(nxt):
            acc = f"{acc} {nxt}"
        else:
            acc = f"{acc}{nxt}"
    return acc


def _looks_like_list_item_text(text: str, width_px: int) -> bool:
    """Return True if a line looks like a vertical menu / inventory list item rather than prose.

    Protects item lists such as:
      "Ash Sapling", "Ash Tree", "Cabbage", "Cabbage Seeds", "Potato", "Iron Sword"
    so they are NEVER merged into a paragraph.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return True

    # Prose sentence punctuation strongly indicates prose (except trailing colon on headings)
    has_sentence_punct = bool(re.search(r"[.,;?!。，；？！]", cleaned))

    if _CJK_RE.search(cleaned):
        # Short CJK item name without sentence punctuation
        return (not has_sentence_punct) and len(cleaned) < PROSE_MIN_CJK_CHARS and width_px < PROSE_MIN_WIDTH_PX

    words = cleaned.split()
    if not words:
        return True

    # Title Case or ALL-CAPS item label (no sentence punctuation, short <= 4 words)
    alpha_words = [re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w) for w in words]
    alpha_words = [w for w in alpha_words if w]
    is_title_or_caps = False
    if alpha_words:
        significant = [w for w in alpha_words if w.lower() not in _TITLE_WORD_SKIP] or alpha_words
        all_cap_start = all(w[0].isupper() for w in significant)
        all_upper = all(w.isupper() for w in significant)
        is_title_or_caps = all_cap_start or all_upper

    if not has_sentence_punct:
        if is_title_or_caps and (len(words) <= 4 or width_px < PROSE_MIN_WIDTH_PX):
            return True
        if len(words) <= 4 and width_px < 250:
            return True

    return False


def _has_lowercase_prose_word(text: str) -> bool:
    """True if text contains at least one lowercase non-connector word (typical of prose, not Title Case)."""
    for tok in str(text or "").split():
        cleaned = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", tok)
        if cleaned and cleaned[0].islower() and cleaned.lower() not in _TITLE_WORD_SKIP:
            return True
    return False


def _is_prose_continuation(upper_text: str, upper_bbox: BBox, lower_text: str, lower_bbox: BBox) -> bool:
    """Return True iff ``upper`` + ``lower`` genuinely form a multi-line prose paragraph (NOT a list)."""
    u_txt = str(upper_text or "").strip()
    l_txt = str(lower_text or "").strip()
    if not u_txt or not l_txt:
        return False

    u_is_list = _looks_like_list_item_text(u_txt, upper_bbox.w)
    l_is_list = _looks_like_list_item_text(l_txt, lower_bbox.w)

    # Lower line starting with a lowercase letter (e.g. "and grants brief immunity") is a strong prose signal
    l_starts_lower = bool(re.match(r"^[a-z]", l_txt))
    has_punct = bool(_PROSE_PUNCT_RE.search(u_txt)) or bool(_PROSE_PUNCT_RE.search(l_txt))

    # A Title Case / ALL-CAPS upper line with <= 4 words & no prose punctuation is a heading/item, not prose
    if u_is_list and not l_starts_lower:
        return False

    # Upper (non-final) line must be substantial prose OR clearly continued by a lowercase prose line
    u_words = len(u_txt.split())
    u_is_cjk_prose = bool(_CJK_RE.search(u_txt)) and len(u_txt) >= PROSE_MIN_CJK_CHARS
    u_is_wide_prose = (u_words >= PROSE_MIN_WORDS) or (upper_bbox.w >= PROSE_MIN_WIDTH_PX) or u_is_cjk_prose

    if u_is_wide_prose:
        if l_is_list and not has_punct and not l_starts_lower:
            return False
        return True

    # Wrapped tooltip sentence (e.g. "Restores 50% HP immediately" / "and grants brief immunity"):
    # lower line starts lowercase AND upper line contains genuine lowercase prose words (not Title Case)
    if l_starts_lower and _has_lowercase_prose_word(u_txt):
        return True

    return False


def _has_row_separator_between(
    image_bgr: Any,
    upper: BBox,
    lower: BBox,
    ref_bg: tuple[int, int, int] | None,
    offset_x: int,
    offset_y: int,
) -> bool:
    """Detect a crisp horizontal divider line or distinct row highlight bar between ``upper`` and ``lower``."""
    if image_bgr is None or ref_bg is None:
        return False
    gap_y1 = upper.y2
    gap_y2 = lower.y
    if gap_y2 - gap_y1 < 2:
        return False
    h, w = image_bgr.shape[:2]
    ly1 = max(0, min(h - 1, gap_y1 - offset_y))
    ly2 = max(ly1 + 1, min(h, gap_y2 - offset_y))
    lx1 = max(0, min(w - 1, max(upper.x, lower.x) - offset_x))
    lx2 = max(lx1 + 1, min(w, min(upper.x2, lower.x2) - offset_x))
    if (lx2 - lx1) < 16 or (ly2 - ly1) < 1:
        return False

    strip = image_bgr[ly1:ly2, lx1:lx2, :3]
    if strip.size == 0:
        return False
    # Check if any full horizontal row in the gap deviates strongly from ref_bg (divider line / selection border)
    row_means_rgb = strip[:, :, ::-1].mean(axis=1)  # shape (gap_h, 3)
    for rgb in row_means_rgb:
        dist = _bg_color_distance((int(rgb[0]), int(rgb[1]), int(rgb[2])), ref_bg)
        if dist > 38.0:
            return True
    return False


def _group_tooltip_paragraphs(
    row_blocks: list[tuple[BBox, str]],
    button_bboxes: list[BBox],
    lang: SourceLang,
    *,
    image_bgr: Any = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[tuple[BBox, str, bool, int, int]]:
    """Group genuinely multi-line prose paragraphs while strictly preserving vertical list items & HUD lines.

    Returns list of ``(bbox, text, is_paragraph, line_count, avg_line_height)``.
    """
    if not row_blocks:
        return []

    row_bgs: list[tuple[int, int, int] | None] = []
    if image_bgr is not None:
        for bbox, _txt in row_blocks:
            bg, _fg = sample_hud_edge_colors(
                image_bgr=image_bgr,
                bbox=bbox,
                offset_x=offset_x,
                offset_y=offset_y,
            )
            row_bgs.append(bg)
    else:
        row_bgs = [None] * len(row_blocks)

    has_btn = [_has_adjacent_button(bbox, button_bboxes) for bbox, _txt in row_blocks]

    clusters: list[list[int]] = []

    for idx, (bbox, txt) in enumerate(row_blocks):
        if has_btn[idx]:
            clusters.append([idx])
            continue

        best_c_idx = -1
        best_v_gap = float("inf")

        for c_idx, member_indices in enumerate(clusters):
            if any(has_btn[m] for m in member_indices):
                continue

            last_idx = member_indices[-1]
            last_bbox, last_txt = row_blocks[last_idx]
            first_bbox = row_blocks[member_indices[0]][0]
            mean_h = sum(row_blocks[m][0].h for m in member_indices) / float(len(member_indices))
            avg_h = (last_bbox.h + bbox.h) / 2.0

            # 1. Similar font size (+-25%)
            if _height_ratio(last_bbox.h, bbox.h) > PARA_MAX_HEIGHT_RATIO:
                continue
            if _height_ratio(mean_h, bbox.h) > PARA_MAX_HEIGHT_RATIO:
                continue

            # 2. Tight vertical gap (<= 0.70 * avg_h)
            v_gap = bbox.y - last_bbox.y2
            if v_gap < PARA_MIN_V_GAP_RATIO * avg_h or v_gap > PARA_MAX_V_GAP_RATIO * avg_h:
                continue

            # 3. Left-aligned (|x1 - x2| <= 1.0 * avg_h) and horizontally overlapping
            if abs(last_bbox.x - bbox.x) > PARA_MAX_LEFT_DIFF_RATIO * avg_h:
                continue
            if abs(first_bbox.x - bbox.x) > PARA_MAX_LEFT_DIFF_RATIO * mean_h:
                continue
            h_ov = min(last_bbox.x2, bbox.x2) - max(last_bbox.x, bbox.x)
            if h_ov <= 0:
                continue

            # 4. Prose vs List Item guard: NEVER merge vertical item lists (Title Case / short <=4 words)
            if not _is_prose_continuation(last_txt, last_bbox, txt, bbox):
                continue

            # 5. Same background color & no horizontal divider line / highlight bar between rows
            if row_bgs[idx] is not None and row_bgs[last_idx] is not None:
                if _bg_color_distance(row_bgs[idx], row_bgs[last_idx]) > PARA_MAX_BG_COLOR_DIFF:  # type: ignore[arg-type]
                    continue
                if _has_row_separator_between(image_bgr, last_bbox, bbox, row_bgs[last_idx], offset_x, offset_y):
                    continue

            if v_gap < best_v_gap:
                best_v_gap = v_gap
                best_c_idx = c_idx

        if best_c_idx >= 0:
            clusters[best_c_idx].append(idx)
        else:
            clusters.append([idx])

    output: list[tuple[BBox, str, bool, int, int]] = []
    for member_indices in clusters:
        if len(member_indices) == 1:
            bbox, txt = row_blocks[member_indices[0]]
            output.append((bbox, txt, False, 1, bbox.h))
        else:
            member_bboxes = [row_blocks[m][0] for m in member_indices]
            member_texts = [row_blocks[m][1] for m in member_indices]
            x1 = min(b.x for b in member_bboxes)
            y1 = min(b.y for b in member_bboxes)
            x2 = max(b.x2 for b in member_bboxes)
            y2 = max(b.y2 for b in member_bboxes)
            union = BBox(x=x1, y=y1, w=max(1, x2 - x1), h=max(1, y2 - y1))
            avg_lh = max(1, int(round(sum(b.h for b in member_bboxes) / float(len(member_bboxes)))))
            joined = _join_paragraph_texts(member_texts, lang)
            output.append((union, joined, True, len(member_indices), avg_lh))

    output.sort(key=lambda item: (item[0].y, item[0].x))
    return output


def merge_hud_lines(
    lines: list[OCRLine],
    lang: SourceLang = SourceLang.EN,
    *,
    frame_bbox: BBox | None = None,
    image_bgr: Any = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[list[HUDLineGroup], list[BBox]]:
    """Hybrid Game Mode grouping: single-line HUD controls + multi-line tooltip paragraphs.

    Rules:
    1. Filters out standalone gamepad/hotkey button icons (LT/RT/LB/RB/LS/RS/L1-R3/A/B/X/Y/E/F/...)
       and returns their bounding boxes as protected ``button_bboxes`` so they are never merged,
       never translated, and never covered by expanded overlays.
    2. Merges horizontal fragments on the same row:
       |cy1 - cy2| < 0.30 * avg_h AND horizontal gap < 1.5 * avg_h.
    3. Groups >= 2 consecutive left-aligned lines with similar height (+-20%), tight vertical gap
       (<= 0.45 * avg_h), no adjacent button icon, and matching background color into a single
       paragraph block (``is_paragraph=True``) with locked width so tooltip descriptions translate
       as complete sentences without overflowing their box.
    4. Keeps all other lines (HUD labels near icons, right-aligned stacks, spaced labels) as
       independent single-line HUD items with smart left/right alignment & safe expansion.
    """
    if not lines:
        return ([], [])

    lang_enum = SourceLang.from_value(lang)
    button_bboxes: list[BBox] = []
    text_lines: list[OCRLine] = []

    for ln in lines:
        cleaned = str(ln.text or "").strip()
        if not cleaned:
            continue
        if is_gamepad_or_button_icon(ln):
            button_bboxes.append(ln.bbox)
        else:
            text_lines.append(ln)

    if not text_lines:
        return ([], button_bboxes)

    # Sort left-to-right, top-to-bottom for deterministic horizontal chaining
    sorted_lines = sorted(text_lines, key=lambda ln: (ln.bbox.y + ln.bbox.h / 2.0, ln.bbox.x))

    # Build horizontal-only clusters first
    row_clusters: list[list[OCRLine]] = []
    for ln in sorted_lines:
        best_cluster_idx = -1
        best_gap = float("inf")

        for idx, cluster in enumerate(row_clusters):
            rightmost = max(cluster, key=lambda item: item.bbox.x2)
            leftmost = min(cluster, key=lambda item: item.bbox.x)

            candidate_anchor: OCRLine | None = None
            if ln.bbox.x >= leftmost.bbox.x and _same_horizontal_line(rightmost.bbox, ln.bbox):
                candidate_anchor = rightmost
            elif ln.bbox.x < leftmost.bbox.x and _same_horizontal_line(ln.bbox, leftmost.bbox):
                candidate_anchor = leftmost

            if candidate_anchor is None:
                continue

            # Guard: if a protected button icon lies between candidate_anchor and ln, do NOT merge
            gap_x1 = min(candidate_anchor.bbox.x2, ln.bbox.x2)
            gap_x2 = max(candidate_anchor.bbox.x, ln.bbox.x)
            blocked_by_btn = False
            if gap_x2 > gap_x1:
                for btn in button_bboxes:
                    if _rows_overlap_vertically(btn, ln.bbox):
                        btn_cx = btn.x + btn.w / 2.0
                        if gap_x1 <= btn_cx <= gap_x2:
                            blocked_by_btn = True
                            break
            if blocked_by_btn:
                continue

            h_gap = abs(gap_x2 - gap_x1)
            if h_gap < best_gap:
                best_gap = h_gap
                best_cluster_idx = idx

        if best_cluster_idx >= 0:
            row_clusters[best_cluster_idx].append(ln)
        else:
            row_clusters.append([ln])

    raw_rows: list[tuple[BBox, str]] = []
    for cluster in row_clusters:
        text = _join_row_texts(cluster, lang_enum)
        if not text:
            continue
        bbox = _union_bbox(cluster)
        raw_rows.append((bbox, text))

    # Sort top-to-bottom, left-to-right
    raw_rows.sort(key=lambda item: (item[0].y, item[0].x))

    # Stage 2: Group tooltip description paragraphs while keeping single-line HUD independent
    grouped = _group_tooltip_paragraphs(
        raw_rows,
        button_bboxes,
        lang_enum,
        image_bgr=image_bgr,
        offset_x=offset_x,
        offset_y=offset_y,
    )

    blocks_meta: list[tuple[TextBlock, bool, int]] = [
        (
            TextBlock(id=idx, text=text, bbox=bbox, line_count=line_count),
            is_para,
            avg_lh,
        )
        for idx, (bbox, text, is_para, line_count, avg_lh) in enumerate(grouped)
    ]

    # Analyze vertical column alignment & button proximity for single-line HUD blocks
    groups = _infer_alignment_and_expansion(blocks_meta, button_bboxes, frame_bbox=frame_bbox)
    return (groups, button_bboxes)


def _infer_alignment_and_expansion(
    blocks_meta: list[tuple[TextBlock, bool, int]],
    button_bboxes: list[BBox],
    *,
    frame_bbox: BBox | None = None,
) -> list[HUDLineGroup]:
    """Determine left/right alignment and safe horizontal expansion space per HUD line."""
    blocks = [item[0] for item in blocks_meta]
    all_obstacles: list[BBox] = list(button_bboxes) + [b.bbox for b in blocks]

    # Precompute which single-line blocks share a right-aligned or left-aligned vertical stack
    right_aligned_counts = [0] * len(blocks)
    left_aligned_counts = [0] * len(blocks)

    for i, (bi, is_para_i, _lh_i) in enumerate(blocks_meta):
        if is_para_i:
            continue
        tol_i = max(6.0, bi.bbox.h * RIGHT_ALIGN_TOLERANCE_RATIO)
        for j, (bj, is_para_j, _lh_j) in enumerate(blocks_meta):
            if i == j or is_para_j:
                continue
            v_dist = abs((bi.bbox.y + bi.bbox.h / 2.0) - (bj.bbox.y + bj.bbox.h / 2.0))
            avg_h = (bi.bbox.h + bj.bbox.h) / 2.0
            if v_dist < 0.6 * avg_h or v_dist > 14.0 * avg_h:
                continue
            if abs(bi.bbox.x2 - bj.bbox.x2) <= tol_i:
                right_aligned_counts[i] += 1
            if abs(bi.bbox.x - bj.bbox.x) <= tol_i:
                left_aligned_counts[i] += 1

    groups: list[HUDLineGroup] = []
    for idx, (blk, is_para, avg_lh) in enumerate(blocks_meta):
        if is_para:
            # Tooltip / description paragraph: hard-lock width, left-aligned, NO horizontal expansion!
            groups.append(
                HUDLineGroup(
                    block=blk,
                    align="left",
                    expand_dir="none",
                    max_expand_left_px=0,
                    max_expand_right_px=0,
                    is_paragraph=True,
                    avg_line_height=avg_lh,
                )
            )
            continue

        b = blk.bbox
        margin_px = max(4, int(round(b.h * 0.25)))

        if frame_bbox is not None:
            left_limit = frame_bbox.x + 2
            right_limit = frame_bbox.x2 - 2
        else:
            left_limit = max(0, b.x - max(160, b.w * 2))
            right_limit = b.x2 + max(160, b.w * 2)

        nearest_left_obstacle_x2 = left_limit
        nearest_right_obstacle_x1 = right_limit
        has_button_on_right = False
        has_button_on_left = False

        for obs in all_obstacles:
            if obs == b:
                continue
            if not _rows_overlap_vertically(obs, b):
                continue
            if obs.x2 <= b.x + 2:
                nearest_left_obstacle_x2 = max(nearest_left_obstacle_x2, obs.x2 + margin_px)
            elif obs.x >= b.x2 - 2:
                nearest_right_obstacle_x1 = min(nearest_right_obstacle_x1, obs.x - margin_px)

        for btn in button_bboxes:
            if not _rows_overlap_vertically(btn, b):
                continue
            max_prox = max(36.0, b.h * BUTTON_PROXIMITY_RATIO)
            if 0 <= (btn.x - b.x2) <= max_prox:
                has_button_on_right = True
            elif 0 <= (b.x - btn.x2) <= max_prox:
                has_button_on_left = True

        free_left = max(0, b.x - nearest_left_obstacle_x2)
        free_right = max(0, nearest_right_obstacle_x1 - b.x2)

        near_right_edge = (
            frame_bbox is not None
            and (frame_bbox.x2 - b.x2) < max(60, int(frame_bbox.w * 0.18))
            and free_left > free_right + max(24, b.h)
        )

        is_right_column = (
            right_aligned_counts[idx] >= 1
            and right_aligned_counts[idx] > left_aligned_counts[idx]
        )

        if has_button_on_right and not has_button_on_left:
            align = "right"
            expand_dir = "left"
        elif has_button_on_left and not has_button_on_right:
            align = "left"
            expand_dir = "right"
        elif is_right_column:
            align = "right"
            expand_dir = "left"
        elif near_right_edge:
            align = "right"
            expand_dir = "left"
        else:
            align = "left"
            expand_dir = "right"

        groups.append(
            HUDLineGroup(
                block=blk,
                align=align,
                expand_dir=expand_dir,
                max_expand_left_px=free_left,
                max_expand_right_px=free_right,
                is_paragraph=False,
                avg_line_height=avg_lh,
            )
        )

    return groups
