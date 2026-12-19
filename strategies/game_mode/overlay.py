from __future__ import annotations

from dataclasses import dataclass
import math

from PyQt6.QtCore import QRect, QRectF, Qt, QTimer, pyqtSlot
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QPainter,
    QPen,
    QShowEvent,
    QTextLayout,
    QTextOption,
)
from PyQt6.QtWidgets import QWidget

from color_sampler import relative_luminance
from models import TEXT_COLOR_RGB_MAP, VALID_TEXT_COLOR_MODES
from overlay_canvas import (
    REGION_BORDER_FLASH_MS,
    apply_click_through_win32,
    apply_exclude_from_capture,
)
from strategies.game_mode.models import GameHUDBlock

# Tight per-line HUD geometry & typography constants
HUD_PAD_X_PX = 3
HUD_PAD_Y_PX = 2
PARAGRAPH_PAD_X_PX = 4          # max 4-6px padding for locked-width tooltip paragraphs
PARAGRAPH_PAD_Y_PX = 3
PANEL_INNER_MARGIN_PX = 6       # strictly stay 6px inside detected dark UI panel bounds
FALLBACK_MAX_WIDTH_FACTOR = 1.12  # hard cap when panel edge has gradient/texture
NEIGHBOR_COLUMN_GAP_PX = 8      # minimum gap from next horizontal block/column
SCREEN_EDGE_MARGIN_PX = 12      # minimum gap from screen edge
HUD_CORNER_RADIUS = 3.5
HUD_FEATHER_PX = 4  # 3-4px soft outer feather
HUD_CORE_MIN_ALPHA = 232
HUD_CORE_MAX_ALPHA = 245

FONT_HEIGHT_RATIO = 0.82           # target fontSize ~0.78-0.85 * bbox height
MIN_FONT_SHRINK_RATIO = 0.75       # single-line transparent HUD: never shrink below 75%
MIN_PANEL_SHRINK_RATIO = 0.55      # solid_bg list/panel & paragraph: shrink down to 55% (min 10px)
MIN_HUD_FONT_PX = 9
MIN_PANEL_FONT_PX = 10
MAX_HUD_FONT_PX = 36
HUD_FONT_FAMILY = "Segoe UI"


@dataclass
class _PreparedHUDLine:
    core_rect: QRect
    text_rect: QRect
    safe_rect: QRect
    text: str
    font_px: int
    alignment: Qt.AlignmentFlag
    bg_color: tuple[int, int, int]
    fg_color: tuple[int, int, int]
    is_paragraph: bool = False
    clip_strict: bool = False


def compute_hud_font_and_rect(
    text: str,
    base_rect: QRect,
    *,
    align: str,
    expand_dir: str,
    max_expand_left: int,
    max_expand_right: int,
    canvas_w: int,
    canvas_h: int,
    locked_font_px: int | None = None,
) -> tuple[QRect, QRect, int, str]:
    """Compute single-line HUD font size and tight rect with smart expansion & min-75% shrink.

    Returns ``(core_rect, text_rect, font_px, final_text)``.
    """
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return (base_rect, base_rect, MIN_HUD_FONT_PX, "")

    base_font_px = max(
        MIN_HUD_FONT_PX,
        min(MAX_HUD_FONT_PX, int(round(base_rect.height() * FONT_HEIGHT_RATIO))),
    )
    if locked_font_px is not None and locked_font_px >= MIN_HUD_FONT_PX:
        target_font_px = locked_font_px
    else:
        target_font_px = base_font_px

    min_font_px = max(MIN_HUD_FONT_PX, int(round(target_font_px * MIN_FONT_SHRINK_RATIO)))

    # Tight padding around original bbox
    core_x1 = max(0, base_rect.left() - HUD_PAD_X_PX)
    core_y1 = max(0, base_rect.top() - HUD_PAD_Y_PX)
    core_x2 = min(canvas_w, base_rect.left() + base_rect.width() + HUD_PAD_X_PX)
    core_y2 = min(canvas_h, base_rect.top() + base_rect.height() + HUD_PAD_Y_PX)
    base_core_w = max(4, core_x2 - core_x1)
    base_core_h = max(4, core_y2 - core_y1)

    font = QFont(HUD_FONT_FAMILY)
    font.setWeight(QFont.Weight.DemiBold)

    def _measure_single_line(px: int) -> float:
        font.setPixelSize(px)
        fm = QFontMetricsF(font)
        return float(fm.horizontalAdvance(cleaned))

    avail_inner_base = max(4.0, float(base_core_w - 2 * HUD_PAD_X_PX))
    text_w_target = _measure_single_line(target_font_px)

    chosen_font_px = target_font_px
    extra_needed = max(0, int(round(text_w_target - avail_inner_base)) + 2)

    # Available safe expansion within canvas & obstacle limits
    safe_left = max(0, min(int(max_expand_left), core_x1))
    safe_right = max(0, min(int(max_expand_right), canvas_w - core_x2))

    expand_left = 0
    expand_right = 0

    if extra_needed > 0:
        # 1. Try expanding toward the free/safe side first (keeping anchored edge fixed)
        if expand_dir == "left" or align == "right":
            if extra_needed <= safe_left:
                expand_left = extra_needed
                extra_needed = 0
            else:
                # 2. Try gentle font shrink down to 75% combined with safe leftward expansion
                fitted = False
                for px in range(target_font_px - 1, min_font_px - 1, -1):
                    w_px = _measure_single_line(px)
                    need_px = max(0, int(round(w_px - avail_inner_base)) + 2)
                    if need_px <= safe_left:
                        chosen_font_px = px
                        expand_left = need_px
                        extra_needed = 0
                        fitted = True
                        break
                if not fitted:
                    chosen_font_px = min_font_px
                    expand_left = safe_left
                    w_min = _measure_single_line(min_font_px)
                    extra_needed = max(0, int(round(w_min - (avail_inner_base + expand_left))) + 2)
        else:
            if extra_needed <= safe_right:
                expand_right = extra_needed
                extra_needed = 0
            else:
                fitted = False
                for px in range(target_font_px - 1, min_font_px - 1, -1):
                    w_px = _measure_single_line(px)
                    need_px = max(0, int(round(w_px - avail_inner_base)) + 2)
                    if need_px <= safe_right:
                        chosen_font_px = px
                        expand_right = need_px
                        extra_needed = 0
                        fitted = True
                        break
                if not fitted:
                    chosen_font_px = min_font_px
                    expand_right = safe_right
                    w_min = _measure_single_line(min_font_px)
                    extra_needed = max(0, int(round(w_min - (avail_inner_base + expand_right))) + 2)

    final_x1 = max(0, core_x1 - expand_left)
    final_x2 = min(canvas_w, core_x2 + expand_right)
    final_core = QRect(final_x1, core_y1, max(4, final_x2 - final_x1), base_core_h)
    text_rect = QRect(
        final_core.left() + HUD_PAD_X_PX,
        final_core.top(),
        max(4, final_core.width() - 2 * HUD_PAD_X_PX),
        final_core.height(),
    )

    # Last-resort single-line elision if text still overflows after max safe expansion + 75% shrink
    font.setPixelSize(chosen_font_px)
    fm = QFontMetricsF(font)
    final_text = cleaned
    if fm.horizontalAdvance(cleaned) > float(text_rect.width()) + 1.0:
        final_text = fm.elidedText(cleaned, Qt.TextElideMode.ElideRight, float(text_rect.width()))

    return (final_core, text_rect, chosen_font_px, final_text)


def _elide_wrapped_paragraph(
    text: str,
    font: QFont,
    max_w: float,
    max_h: float,
) -> str:
    """Wrap paragraph inside max_w and elide last visible line if still taller than max_h."""
    safe_w = max(8.0, float(max_w))
    safe_h = max(8.0, float(max_h))
    fm = QFontMetricsF(font)
    line_h = max(1.0, float(fm.lineSpacing()))
    max_lines = max(1, int(math.floor((safe_h + 1.0) / line_h)))

    opt = QTextOption(Qt.AlignmentFlag.AlignLeft)
    opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)

    layout = QTextLayout(text, font)
    layout.setTextOption(opt)
    layout.beginLayout()
    visual_lines: list[str] = []
    while True:
        ln = layout.createLine()
        if not ln.isValid():
            break
        ln.setLineWidth(safe_w)
        s = ln.textStart()
        n = ln.textLength()
        visual_lines.append(text[s : s + n].rstrip())
    layout.endLayout()

    if not visual_lines:
        return fm.elidedText(text, Qt.TextElideMode.ElideRight, safe_w)
    if len(visual_lines) <= max_lines:
        return "\n".join(visual_lines)

    head = visual_lines[: max_lines - 1]
    tail = " ".join(part.strip() for part in visual_lines[max_lines - 1 :] if part.strip())
    elided_tail = fm.elidedText(tail, Qt.TextElideMode.ElideRight, safe_w)
    return "\n".join(head + [elided_tail])


def compute_safe_panel_rect(
    base_rect: QRect,
    *,
    panel_rect: QRect | None,
    neighbor_right_x: int | None,
    canvas_w: int,
    canvas_h: int,
    is_paragraph: bool,
) -> QRect:
    """Compute strictly bounded ``safe_rect`` for any solid_bg list item or paragraph.

    - If ``panel_rect`` is detected: strictly inside ``panel_rect`` minus 6px inner margin.
    - If ``panel_rect`` is unavailable (gradient/textured UI): cap width at
      ``min(base_rect.width() * 1.12, neighbor_right_x - 8 - x1, canvas_w - 12 - x1)``.
    """
    pad_x = PARAGRAPH_PAD_X_PX if is_paragraph else HUD_PAD_X_PX
    pad_y = PARAGRAPH_PAD_Y_PX if is_paragraph else HUD_PAD_Y_PX

    x1 = max(SCREEN_EDGE_MARGIN_PX if base_rect.left() >= SCREEN_EDGE_MARGIN_PX else 0, base_rect.left() - pad_x)
    y1 = max(0, base_rect.top() - pad_y)
    y2 = min(canvas_h, base_rect.top() + base_rect.height() + pad_y)

    if panel_rect is not None and not panel_rect.isEmpty():
        p_left = max(0, panel_rect.left() + PANEL_INNER_MARGIN_PX)
        p_top = max(0, panel_rect.top() + PANEL_INNER_MARGIN_PX)
        p_right = min(canvas_w - SCREEN_EDGE_MARGIN_PX, panel_rect.left() + panel_rect.width() - PANEL_INNER_MARGIN_PX)
        p_bottom = min(canvas_h, panel_rect.top() + panel_rect.height() - PANEL_INNER_MARGIN_PX)
        if p_right <= p_left + 12:
            p_right = min(canvas_w, panel_rect.left() + panel_rect.width() - PANEL_INNER_MARGIN_PX)

        # Anchor left inside panel, cap right strictly inside panel AND before any right neighbor column
        sx1 = max(x1, p_left)
        sy1 = max(y1, p_top)
        sy2 = min(y2, p_bottom) if p_bottom > sy1 + 10 else y2

        if is_paragraph:
            max_x2 = min(base_rect.left() + base_rect.width() + pad_x, p_right)
        else:
            max_x2 = p_right

        if neighbor_right_x is not None:
            max_x2 = min(max_x2, neighbor_right_x - NEIGHBOR_COLUMN_GAP_PX)

        sx2 = max(sx1 + 12, max_x2)
        return QRect(sx1, sy1, max(12, sx2 - sx1), max(10, sy2 - sy1))

    # Fallback when panel bounds cannot be reliably detected (textured/gradient panel):
    if is_paragraph:
        cap_w = base_rect.width() + 2 * pad_x
    else:
        cap_w = max(base_rect.width(), int(round(base_rect.width() * FALLBACK_MAX_WIDTH_FACTOR))) + 2 * pad_x
    max_x2 = min(x1 + cap_w, canvas_w - SCREEN_EDGE_MARGIN_PX)
    if neighbor_right_x is not None:
        max_x2 = min(max_x2, neighbor_right_x - NEIGHBOR_COLUMN_GAP_PX)
    sx2 = max(x1 + 12, max_x2)
    return QRect(x1, y1, max(12, sx2 - x1), max(10, y2 - y1))


def compute_panel_single_line_layout(
    text: str,
    base_rect: QRect,
    safe_rect: QRect,
    *,
    locked_font_px: int | None = None,
) -> tuple[QRect, QRect, int, str]:
    """Fit single-line list/table text strictly inside ``safe_rect``.

    Shrinks fontSize smoothly down to 55% (minimum 10px); if still longer, cleanly elides with '...'.
    NEVER overflows ``safe_rect``.
    """
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return (safe_rect, safe_rect, MIN_PANEL_FONT_PX, "")

    base_font_px = max(
        MIN_PANEL_FONT_PX,
        min(MAX_HUD_FONT_PX, int(round(base_rect.height() * FONT_HEIGHT_RATIO))),
    )
    target_px = (
        locked_font_px
        if (locked_font_px is not None and locked_font_px >= MIN_PANEL_FONT_PX)
        else base_font_px
    )
    min_px = max(MIN_PANEL_FONT_PX, int(round(target_px * MIN_PANEL_SHRINK_RATIO)))

    max_inner_w = max(8.0, float(safe_rect.width() - 2 * HUD_PAD_X_PX))
    font = QFont(HUD_FONT_FAMILY)
    font.setWeight(QFont.Weight.DemiBold)

    # Binary search largest font in [min_px, target_px] that fits inside max_inner_w
    lo = min_px
    hi = max(min_px, target_px)
    chosen_px = min_px
    fits = False
    while lo <= hi:
        mid = (lo + hi) // 2
        font.setPixelSize(mid)
        fm = QFontMetricsF(font)
        if float(fm.horizontalAdvance(cleaned)) <= max_inner_w:
            chosen_px = mid
            fits = True
            lo = mid + 1
        else:
            hi = mid - 1

    font.setPixelSize(chosen_px)
    fm = QFontMetricsF(font)
    if fits:
        final_text = cleaned
        needed_w = int(math.ceil(float(fm.horizontalAdvance(cleaned)))) + 2 * HUD_PAD_X_PX + 2
    else:
        final_text = fm.elidedText(cleaned, Qt.TextElideMode.ElideRight, max_inner_w)
        needed_w = safe_rect.width()

    # Keep core_rect tightly wrapping at least base_rect width (clamped inside safe_rect!)
    base_span = min(safe_rect.width(), base_rect.width() + 2 * HUD_PAD_X_PX)
    core_w = max(base_span, min(safe_rect.width(), needed_w))
    core_rect = QRect(safe_rect.left(), safe_rect.top(), max(8, core_w), safe_rect.height())
    text_rect = QRect(
        core_rect.left() + HUD_PAD_X_PX,
        core_rect.top(),
        max(8, core_rect.width() - 2 * HUD_PAD_X_PX),
        core_rect.height(),
    )
    return (core_rect, text_rect, chosen_px, final_text)


def compute_paragraph_font_and_rect(
    text: str,
    base_rect: QRect,
    *,
    line_count: int,
    avg_line_height_logical: float,
    canvas_w: int,
    canvas_h: int,
    locked_font_px: int | None = None,
    panel_rect: QRect | None = None,
    neighbor_right_x: int | None = None,
) -> tuple[QRect, QRect, int, str]:
    """Hard-lock paragraph strictly inside ``safe_rect``, enable WordWrap, and binary-search fontSize
    down to 55% (minimum 10px) until BOTH width and height fit inside ``safe_rect``.
    """
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return (base_rect, base_rect, MIN_PANEL_FONT_PX, "")

    safe_rect = compute_safe_panel_rect(
        base_rect,
        panel_rect=panel_rect,
        neighbor_right_x=neighbor_right_x,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        is_paragraph=True,
    )

    text_rect = QRect(
        safe_rect.left() + PARAGRAPH_PAD_X_PX,
        safe_rect.top() + PARAGRAPH_PAD_Y_PX,
        max(8, safe_rect.width() - 2 * PARAGRAPH_PAD_X_PX),
        max(8, safe_rect.height() - 2 * PARAGRAPH_PAD_Y_PX),
    )

    est_line_h = (
        float(avg_line_height_logical)
        if avg_line_height_logical > 0
        else float(base_rect.height()) / float(max(1, line_count))
    )
    base_font_px = max(
        MIN_PANEL_FONT_PX,
        min(MAX_HUD_FONT_PX, int(round(est_line_h * FONT_HEIGHT_RATIO))),
    )
    target_font_px = (
        locked_font_px
        if (locked_font_px is not None and locked_font_px >= MIN_PANEL_FONT_PX)
        else base_font_px
    )
    min_font_px = max(MIN_PANEL_FONT_PX, int(round(target_font_px * MIN_PANEL_SHRINK_RATIO)))

    font = QFont(HUD_FONT_FAMILY)
    font.setWeight(QFont.Weight.DemiBold)
    measure_flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap)
    safe_w = float(text_rect.width())
    safe_h = float(text_rect.height())

    # Binary search largest font in [min_font_px, target_font_px] where BOTH width & height fit
    lo = min_font_px
    hi = max(min_font_px, target_font_px)
    chosen_px = min_font_px
    fits = False
    while lo <= hi:
        mid = (lo + hi) // 2
        font.setPixelSize(mid)
        fm = QFontMetricsF(font)
        br = fm.boundingRect(QRectF(0.0, 0.0, safe_w, 100_000.0), measure_flags, cleaned)
        if float(br.width()) <= safe_w + 1.0 and float(br.height()) <= safe_h + 1.5:
            chosen_px = mid
            fits = True
            lo = mid + 1
        else:
            hi = mid - 1

    if fits:
        return (safe_rect, text_rect, chosen_px, cleaned)

    font.setPixelSize(min_font_px)
    elided = _elide_wrapped_paragraph(cleaned, font, safe_w, safe_h)
    return (safe_rect, text_rect, min_font_px, elided)


def _draw_soft_edge_backdrop(
    painter: QPainter,
    core_rect: QRect,
    bg_rgb: tuple[int, int, int],
    core_alpha: int,
) -> None:
    """Draw a high-opacity core covering original text with a 3-4px feathered soft outer edge."""
    r, g, b = bg_rgb
    painter.setPen(Qt.PenStyle.NoPen)

    # Outer soft-edge feather rings (4px -> 1px) so the patch blends naturally into game footage
    feather_steps = (
        (4.0, 0.08),
        (3.0, 0.16),
        (2.0, 0.30),
        (1.0, 0.52),
    )
    base_f = QRectF(core_rect)
    for expand_px, alpha_factor in feather_steps:
        step_alpha = max(8, min(220, int(round(core_alpha * alpha_factor))))
        painter.setBrush(QColor(r, g, b, step_alpha))
        painter.drawRoundedRect(
            base_f.adjusted(-expand_px, -expand_px, expand_px, expand_px),
            HUD_CORNER_RADIUS + expand_px * 0.55,
            HUD_CORNER_RADIUS + expand_px * 0.55,
        )

    # High-opacity core (232..245) completely hiding original white/bright game text underneath
    painter.setBrush(QColor(r, g, b, core_alpha))
    painter.drawRoundedRect(base_f, HUD_CORNER_RADIUS, HUD_CORNER_RADIUS)


def _draw_hud_text_with_shadow(
    painter: QPainter,
    text_rect: QRect,
    alignment: Qt.AlignmentFlag,
    text: str,
    fg_rgb: tuple[int, int, int],
    *,
    is_paragraph: bool = False,
) -> None:
    """Draw crisp HUD text (single-line or wrapped tooltip paragraph) with subtle drop shadow."""
    wrap_flag = Qt.TextFlag.TextWordWrap if is_paragraph else Qt.TextFlag.TextSingleLine
    flags = int(alignment | wrap_flag)
    rect_f = QRectF(text_rect)

    is_light_text = relative_luminance(fg_rgb) >= 0.25
    shadow_base = (4, 8, 14) if is_light_text else (245, 248, 252)

    # Subtle 2-layer drop shadow (down-right)
    painter.setPen(QColor(shadow_base[0], shadow_base[1], shadow_base[2], 95))
    painter.drawText(rect_f.translated(0.9, 1.5), flags, text)

    painter.setPen(QColor(shadow_base[0], shadow_base[1], shadow_base[2], 170))
    painter.drawText(rect_f.translated(0.0, 1.0), flags, text)

    painter.setPen(QColor(fg_rgb[0], fg_rgb[1], fg_rgb[2], 255))
    painter.drawText(rect_f, flags, text)


class GameOverlayCanvas(QWidget):
    """Dedicated Game Mode frameless click-through HUD overlay.

    Features:
    - Tight per-line opaque backing (alpha 232-245) sampled from 2px outer edge with 4px soft feather.
    - Single-line rendering with per-line font size (~0.82 * bbox height) and smart left/right expansion.
    - Clean sans-serif Vietnamese font with subtle drop-shadow.
    - Zero shared mutable state with Movie Mode's OverlayCanvas.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._blocks: list[GameHUDBlock] = []
        self._prepared: list[_PreparedHUDLine] = []
        self._active_region: QRect | None = None
        self._show_region_border: bool = False
        self._opacity: int = 240
        self._dpr: float = 1.0
        self._text_color_mode: str = "original"

        self.exclude_from_capture_ok: bool = False
        self.click_through_ok: bool = False

        self._region_border_timer = QTimer(self)
        self._region_border_timer.setSingleShot(True)
        self._region_border_timer.timeout.connect(self._hide_region_border)

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )

        self.sync_screen_geometry()

    @property
    def prepared_lines(self) -> list[_PreparedHUDLine]:
        return list(self._prepared)

    def _effective_dpr(self) -> float:
        if self._dpr and self._dpr > 0:
            return self._dpr
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            ratio = float(screen.devicePixelRatio())
            if ratio > 0:
                return ratio
        ratio = float(self.devicePixelRatioF())
        return ratio if ratio > 0 else 1.0

    def _resolve_fg_color(self, block: GameHUDBlock) -> tuple[int, int, int]:
        if self._text_color_mode in TEXT_COLOR_RGB_MAP:
            return TEXT_COLOR_RGB_MAP[self._text_color_mode]
        return block.fg_color

    def _effective_core_alpha(self) -> int:
        # Keep core opacity high (232..245) to prevent original white game text bleeding through
        return max(HUD_CORE_MIN_ALPHA, min(HUD_CORE_MAX_ALPHA, int(self._opacity)))

    def sync_screen_geometry(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geom = screen.geometry()
            ratio = float(screen.devicePixelRatio())
            if ratio > 0:
                self._dpr = ratio
            if self.geometry() != geom:
                self.setGeometry(geom)
        self._recompute_layout()
        self.update()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        hwnd = int(self.winId())
        self.click_through_ok = apply_click_through_win32(hwnd)
        self.exclude_from_capture_ok = apply_exclude_from_capture(hwnd)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._recompute_layout()

    def closeEvent(self, event) -> None:
        if self._region_border_timer.isActive():
            self._region_border_timer.stop()
        super().closeEvent(event)

    def _hide_region_border(self) -> None:
        if self._show_region_border:
            self._show_region_border = False
            self.update()

    def set_blocks(self, blocks: list[GameHUDBlock], dpr: float | None = None) -> None:
        self._blocks = list(blocks) if blocks else []
        if dpr is not None and dpr > 0:
            self._dpr = float(dpr)
        else:
            screen = QGuiApplication.primaryScreen()
            if screen is not None and screen.devicePixelRatio() > 0:
                self._dpr = float(screen.devicePixelRatio())
        self._recompute_layout()
        self.update()

    def set_active_region(
        self,
        region_logical: QRect | None,
        flash_ms: int = REGION_BORDER_FLASH_MS,
    ) -> None:
        if self._region_border_timer.isActive():
            self._region_border_timer.stop()

        if region_logical is None or region_logical.isEmpty():
            self._active_region = None
            self._show_region_border = False
        else:
            self._active_region = QRect(region_logical).normalized()
            duration = max(0, int(flash_ms))
            if duration > 0:
                self._show_region_border = True
                self._region_border_timer.start(duration)
            else:
                self._show_region_border = False

        self._recompute_layout()
        self.update()

    def set_opacity(self, alpha: int) -> None:
        self._opacity = max(120, min(255, int(alpha)))
        self.update()

    def set_text_color_mode(self, mode: str) -> None:
        normalized = str(mode or "original").strip().lower()
        if normalized not in VALID_TEXT_COLOR_MODES:
            normalized = "original"
        if normalized == self._text_color_mode:
            return
        self._text_color_mode = normalized
        self._recompute_layout()
        self.update()

    def set_region_bg_style(self, _style: str) -> None:
        # Game Mode always uses tight 2px edge-sampled backing with soft feather; no-op for API parity.
        pass

    @pyqtSlot()
    def clear_blocks(self) -> None:
        if not self._blocks and not self._prepared:
            return
        self._blocks = []
        self._prepared = []
        self.update()

    def clear_overlay(self, clear_region: bool = False) -> None:
        self._blocks = []
        self._prepared = []
        if clear_region:
            if self._region_border_timer.isActive():
                self._region_border_timer.stop()
            self._active_region = None
            self._show_region_border = False
        self.update()

    def _recompute_layout(self) -> None:
        self._prepared = []
        if not self._blocks:
            return

        canvas_w = self.width()
        canvas_h = self.height()
        if canvas_w <= 0 or canvas_h <= 0:
            return

        dpr = self._effective_dpr()
        origin = self.geometry().topLeft()

        # Precompute logical base_rects so each solid_bg/paragraph knows its nearest horizontal neighbor
        logical_entries: list[tuple[GameHUDBlock, QRect]] = []
        for block in self._blocks:
            text = (block.translated_text or "").strip()
            if not text:
                continue
            lx, ly, lw, lh = block.bbox.to_logical(dpr)
            base_rect = QRect(lx - origin.x(), ly - origin.y(), lw, lh)
            if base_rect.width() < 4 or base_rect.height() < 4:
                continue
            logical_entries.append((block, base_rect))

        for idx, (block, base_rect) in enumerate(logical_entries):
            text = (block.translated_text or "").strip()

            panel_rect: QRect | None = None
            if block.panel_bounds is not None:
                px, py, pw, ph = block.panel_bounds.to_logical(dpr)
                panel_rect = QRect(px - origin.x(), py - origin.y(), pw, ph)

            # Find nearest right-side block overlapping vertically (prevents colliding with adjacent column)
            neighbor_right_x: int | None = None
            b_top = base_rect.top()
            b_bot = base_rect.top() + base_rect.height()
            b_right = base_rect.left() + base_rect.width()
            for jdx, (_other_blk, o_rect) in enumerate(logical_entries):
                if jdx == idx:
                    continue
                o_top = o_rect.top()
                o_bot = o_rect.top() + o_rect.height()
                if min(b_bot, o_bot) > max(b_top, o_top) and o_rect.left() >= b_right - 2:
                    if neighbor_right_x is None or o_rect.left() < neighbor_right_x:
                        neighbor_right_x = o_rect.left()

            use_paragraph_wrap = bool(block.is_paragraph)
            is_panel_constrained = bool(block.is_paragraph) or (
                block.bg_type == "solid_bg" and block.align != "right"
            )

            if block.is_paragraph:
                avg_lh_logical = float(block.avg_line_height) / dpr if block.avg_line_height > 0 else 0.0
                core_rect, text_rect, font_px, final_text = compute_paragraph_font_and_rect(
                    text=text,
                    base_rect=base_rect,
                    line_count=max(1, int(block.line_count or 1)),
                    avg_line_height_logical=avg_lh_logical,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    locked_font_px=block.locked_font_px,
                    panel_rect=panel_rect,
                    neighbor_right_x=neighbor_right_x,
                )
                safe_rect = QRect(core_rect)
                alignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
            elif is_panel_constrained:
                # Single-line item in list/table/solid panel: hard-lock inside safe_rect,
                # shrink font down to 55% (min 10px), or elide with '...' (NEVER overflow!)
                safe_rect = compute_safe_panel_rect(
                    base_rect,
                    panel_rect=panel_rect,
                    neighbor_right_x=neighbor_right_x,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    is_paragraph=False,
                )
                core_rect, text_rect, font_px, final_text = compute_panel_single_line_layout(
                    text=text,
                    base_rect=base_rect,
                    safe_rect=safe_rect,
                    locked_font_px=block.locked_font_px,
                )
                alignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            else:
                # Single-line 3D HUD or right-aligned button-adjacent HUD (preserves smart leftward expansion!)
                max_left_l = int(round(block.max_expand_left_px / dpr))
                max_right_l = int(round(block.max_expand_right_px / dpr))

                if panel_rect is not None and not panel_rect.isEmpty():
                    p_left_bound = panel_rect.left() + PANEL_INNER_MARGIN_PX
                    p_right_bound = panel_rect.left() + panel_rect.width() - PANEL_INNER_MARGIN_PX
                    max_left_l = min(max_left_l, max(0, base_rect.left() - p_left_bound))
                    max_right_l = min(max_right_l, max(0, p_right_bound - (base_rect.left() + base_rect.width())))

                core_rect, text_rect, font_px, final_text = compute_hud_font_and_rect(
                    text=text,
                    base_rect=base_rect,
                    align=block.align,
                    expand_dir=block.expand_dir,
                    max_expand_left=max_left_l,
                    max_expand_right=max_right_l,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    locked_font_px=block.locked_font_px,
                )
                safe_rect = QRect(core_rect)

                if block.align == "right":
                    alignment = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                elif block.align == "center":
                    alignment = Qt.AlignmentFlag.AlignCenter
                else:
                    alignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

            if block.locked_font_px is None:
                block.locked_font_px = font_px

            self._prepared.append(
                _PreparedHUDLine(
                    core_rect=core_rect,
                    text_rect=text_rect,
                    safe_rect=safe_rect,
                    text=final_text,
                    font_px=font_px,
                    alignment=alignment,
                    bg_color=block.bg_color,
                    fg_color=self._resolve_fg_color(block),
                    is_paragraph=use_paragraph_wrap,
                    clip_strict=is_panel_constrained,
                )
            )

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if self._show_region_border and self._active_region is not None and not self._active_region.isEmpty():
            origin = self.geometry().topLeft()
            local_region = self._active_region.translated(-origin.x(), -origin.y())
            border_rect = QRectF(local_region).adjusted(1.0, 1.0, -1.0, -1.0)
            pen = QPen(QColor(16, 185, 129, 215), 1.5)
            pen.setStyle(Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([6.0, 4.0])
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(border_rect, 6.0, 6.0)

        if not self._prepared:
            painter.end()
            return

        core_alpha = self._effective_core_alpha()
        font = QFont(HUD_FONT_FAMILY)
        font.setWeight(QFont.Weight.DemiBold)

        for item in self._prepared:
            painter.save()
            # Absolute guardrail: clip both backdrop AND text strictly inside safe_rect for panels/paragraphs
            if item.clip_strict or item.is_paragraph:
                painter.setClipRect(item.safe_rect)
            _draw_soft_edge_backdrop(
                painter=painter,
                core_rect=item.core_rect,
                bg_rgb=item.bg_color,
                core_alpha=core_alpha,
            )
            font.setPixelSize(item.font_px)
            painter.setFont(font)
            _draw_hud_text_with_shadow(
                painter=painter,
                text_rect=item.text_rect,
                alignment=item.alignment,
                text=item.text,
                fg_rgb=item.fg_color,
                is_paragraph=item.is_paragraph,
            )
            painter.restore()

        painter.end()
