from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import sys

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
from models import (
    TEXT_COLOR_RGB_MAP,
    TranslatedBlock,
    VALID_REGION_BG_STYLES,
    VALID_TEXT_COLOR_MODES,
)

# Win32 Display Affinity & Extended Window Style constants
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020

MIN_FONT_SIZE = 8
MIN_MAX_FONT_SIZE = 10
MAX_FONT_SIZE = 26
PAD_X_PX = 4
PAD_Y_PX = 2
MIN_OPACITY = 120
MAX_OPACITY = 255
DEFAULT_OPACITY = 245
BLOCK_RADIUS = 4.0
FROSTED_BLOCK_RADIUS = 6.0
NEIGHBOR_GAP_PX = 1
REGION_BORDER_FLASH_MS = 800
STANDARD_OUTLINE_PX = 1.3
TRANSPARENT_OUTLINE_PX = 2.2

_DARK_OUTLINE_COLOR = QColor(8, 12, 20, 238)
_LIGHT_OUTLINE_COLOR = QColor(248, 250, 252, 238)


def apply_exclude_from_capture(hwnd: int) -> bool:
    """Exclude a Win32 window from screen capture (Windows 10 2004+ WDA_EXCLUDEFROMCAPTURE)."""
    if sys.platform != "win32":
        return False
    try:
        hwnd_val = int(hwnd)
        if hwnd_val == 0:
            return False
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        fn = user32.SetWindowDisplayAffinity
        fn.argtypes = [wintypes.HWND, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        ok = fn(wintypes.HWND(hwnd_val), wintypes.DWORD(WDA_EXCLUDEFROMCAPTURE))
        return bool(ok)
    except Exception:
        return False


def apply_click_through_win32(hwnd: int) -> bool:
    """Apply WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE to a Win32 window."""
    if sys.platform != "win32":
        return False
    try:
        hwnd_val = int(hwnd)
        if hwnd_val == 0:
            return False

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        is_64bit = ctypes.sizeof(ctypes.c_void_p) == 8
        long_ptr_type = ctypes.c_ssize_t if is_64bit else ctypes.c_long

        if is_64bit and hasattr(user32, "GetWindowLongPtrW") and hasattr(user32, "SetWindowLongPtrW"):
            get_long = user32.GetWindowLongPtrW
            set_long = user32.SetWindowLongPtrW
        else:
            get_long = user32.GetWindowLongW
            set_long = user32.SetWindowLongW

        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long.restype = long_ptr_type
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, long_ptr_type]
        set_long.restype = long_ptr_type

        ctypes.set_last_error(0)
        current_style = int(get_long(wintypes.HWND(hwnd_val), GWL_EXSTYLE))
        err = ctypes.get_last_error()
        if current_style == 0 and err != 0:
            return False

        new_style = current_style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE

        ctypes.set_last_error(0)
        prev = int(set_long(wintypes.HWND(hwnd_val), GWL_EXSTYLE, long_ptr_type(new_style)))
        err = ctypes.get_last_error()
        if prev == 0 and err != 0:
            return False

        # Flush frame/style changes so Windows applies click-through immediately
        set_pos = user32.SetWindowPos
        set_pos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        set_pos.restype = wintypes.BOOL
        set_pos(
            wintypes.HWND(hwnd_val),
            wintypes.HWND(0),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        )
        return True
    except Exception:
        return False


@dataclass
class _PreparedBlock:
    rect: QRect
    inner_rect: QRect
    text: str
    font_px: int
    alignment: Qt.AlignmentFlag
    bg_color: tuple[int, int, int]
    fg_color: tuple[int, int, int]


def _safe_padding(w: int, h: int) -> tuple[int, int]:
    pad_x = PAD_X_PX if w > 2 * PAD_X_PX + 4 else max(0, (w - 4) // 2)
    pad_y = PAD_Y_PX if h > 2 * PAD_Y_PX + 4 else max(0, (h - 4) // 2)
    return (pad_x, pad_y)


def _measure_text_bounds(
    text: str,
    font: QFont,
    inner_w: float,
    measure_flags: int,
) -> tuple[float, float]:
    """Measure exact wrapped bounding width & height via QFontMetricsF."""
    fm = QFontMetricsF(font)
    br = fm.boundingRect(QRectF(0.0, 0.0, max(1.0, inner_w), 100_000.0), measure_flags, text)
    return (float(br.width()), float(br.height()))


def _elide_multiline_text(
    text: str,
    font: QFont,
    inner_w: float,
    inner_h: float,
    measure_flags: int,
) -> str:
    """Wrap and elide the last visible line so text never overflows inner_rect."""
    safe_w = max(1.0, float(inner_w))
    safe_h = max(1.0, float(inner_h))
    fm = QFontMetricsF(font)

    w0, h0 = _measure_text_bounds(text, font, safe_w, measure_flags)
    if w0 <= safe_w and h0 <= safe_h:
        return text

    line_h = max(1.0, float(fm.lineSpacing()))
    max_lines = max(1, int(math.floor((safe_h + 0.5) / line_h)))

    opt = QTextOption(Qt.AlignmentFlag.AlignLeft)
    opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)

    visual_lines: list[str] = []
    for para in text.split("\n"):
        if not para:
            visual_lines.append("")
            continue
        layout = QTextLayout(para, font)
        layout.setTextOption(opt)
        layout.beginLayout()
        while True:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(safe_w)
            start = line.textStart()
            length = line.textLength()
            visual_lines.append(para[start : start + length].rstrip())
        layout.endLayout()

    if not visual_lines:
        return fm.elidedText(text, Qt.TextElideMode.ElideRight, safe_w)

    while max_lines >= 1:
        if len(visual_lines) <= max_lines:
            candidate_lines = [
                fm.elidedText(ln, Qt.TextElideMode.ElideRight, safe_w)
                if fm.horizontalAdvance(ln) > safe_w
                else ln
                for ln in visual_lines
            ]
        else:
            head = visual_lines[: max_lines - 1]
            tail = " ".join(part.strip() for part in visual_lines[max_lines - 1 :] if part.strip())
            elided_tail = fm.elidedText(tail, Qt.TextElideMode.ElideRight, safe_w)
            candidate_lines = head + [elided_tail]

        candidate = "\n".join(candidate_lines).strip()
        cw, ch = _measure_text_bounds(candidate, font, safe_w, measure_flags)
        if cw <= safe_w + 0.5 and ch <= safe_h + 0.5:
            return candidate
        max_lines -= 1

    return fm.elidedText(text.replace("\n", " "), Qt.TextElideMode.ElideRight, safe_w)


def _find_best_font_and_text(
    text: str,
    inner_w: int,
    inner_h: int,
    max_size: int,
    min_size: int = MIN_FONT_SIZE,
) -> tuple[int, str]:
    """Binary search in [min_size, max_size] via QFontMetricsF, eliding if still too long at min_size."""
    safe_w = float(max(1, inner_w))
    safe_h = float(max(1, inner_h))
    lo = min_size
    hi = max(min_size, int(max_size))
    best_size = min_size
    fits = False

    measure_flags = int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap)
    font = QFont("Segoe UI")

    while lo <= hi:
        mid = (lo + hi) // 2
        font.setPixelSize(mid)
        mw, mh = _measure_text_bounds(text, font, safe_w, measure_flags)
        if mw <= safe_w and mh <= safe_h:
            best_size = mid
            fits = True
            lo = mid + 1
        else:
            hi = mid - 1

    if fits:
        return (best_size, text)

    font.setPixelSize(min_size)
    elided = _elide_multiline_text(text, font, safe_w, safe_h, measure_flags)
    return (min_size, elided)


def _horiz_overlap(a: QRect, b: QRect) -> bool:
    return a.left() <= b.right() and b.left() <= a.right()


def _outline_color_for_fg(fg_rgb: tuple[int, int, int]) -> QColor:
    if relative_luminance(fg_rgb) >= 0.25:
        return _DARK_OUTLINE_COLOR
    return _LIGHT_OUTLINE_COLOR


def _draw_outlined_text(
    painter: QPainter,
    rect_f: QRectF,
    flags: int,
    text: str,
    fg_color: QColor,
    outline_color: QColor,
    outline_px: float,
) -> None:
    """Draw crisp multi-direction outlined text (preserving exact alignment, wrapping, and diacritics)."""
    r = max(1.0, float(outline_px))
    if r >= 2.0:
        # Bold 2.2px cinema subtitle stroke (8 outer + 4 inner offsets for solid rim)
        diag = r * 0.7071
        inner = r * 0.5
        offsets = (
            (-r, 0.0),
            (r, 0.0),
            (0.0, -r),
            (0.0, r),
            (-diag, -diag),
            (diag, -diag),
            (-diag, diag),
            (diag, diag),
            (-inner, 0.0),
            (inner, 0.0),
            (0.0, -inner),
            (0.0, inner),
        )
    else:
        # Clean 1.2-1.5px outline + subtle bottom drop shadow
        offsets = (
            (-r, 0.0),
            (r, 0.0),
            (0.0, -r),
            (0.0, r),
            (0.0, r + 0.4),
        )

    painter.setPen(outline_color)
    for dx, dy in offsets:
        painter.drawText(rect_f.translated(dx, dy), flags, text)

    painter.setPen(fg_color)
    painter.drawText(rect_f, flags, text)


class OverlayCanvas(QWidget):
    """Frameless, click-through, capture-excluded fullscreen overlay rendering translated blocks."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._blocks: list[TranslatedBlock] = []
        self._prepared: list[_PreparedBlock] = []
        self._active_region: QRect | None = None
        self._show_region_border: bool = False
        self._opacity: int = DEFAULT_OPACITY
        self._dpr: float = 1.0
        self._text_color_mode: str = "original"
        self._region_bg_style: str = "frosted_dark"

        self.exclude_from_capture_ok: bool = False
        self.click_through_ok: bool = False

        # Auto-hide timer for the dashed region confirmation border (0.8s)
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
    def is_region_border_visible(self) -> bool:
        return bool(self._show_region_border and self._active_region is not None)

    @property
    def prepared_blocks(self) -> list[_PreparedBlock]:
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

    def _resolve_fg_color(self, block: TranslatedBlock) -> tuple[int, int, int]:
        if self._text_color_mode in TEXT_COLOR_RGB_MAP:
            return TEXT_COLOR_RGB_MAP[self._text_color_mode]
        return block.fg_color

    def sync_screen_geometry(self) -> None:
        """Align overlay geometry and DPR to the primary screen's logical geometry."""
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

    def set_blocks(self, blocks: list[TranslatedBlock], dpr: float | None = None) -> None:
        """Replace rendered translated blocks and refresh layout."""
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
        """Set or clear the logical screen QRect for REGION mode, flashing the border for 0.8s."""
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
        """Set background fill opacity (clamped to 120..255)."""
        self._opacity = max(MIN_OPACITY, min(MAX_OPACITY, int(alpha)))
        self.update()

    def set_text_color_mode(self, mode: str) -> None:
        """Set foreground text color mode ('original', 'white', 'yellow', 'cyan', 'black')."""
        normalized = str(mode or "original").strip().lower()
        if normalized not in VALID_TEXT_COLOR_MODES:
            normalized = "original"
        if normalized == self._text_color_mode:
            return
        self._text_color_mode = normalized
        self._recompute_layout()
        self.update()

    def set_region_bg_style(self, style: str) -> None:
        """Set REGION background style ('frosted_dark', 'transparent_outline', 'match_bg')."""
        normalized = str(style or "frosted_dark").strip().lower()
        if normalized not in VALID_REGION_BG_STYLES:
            normalized = "frosted_dark"
        if normalized == self._region_bg_style:
            return
        self._region_bg_style = normalized
        self._recompute_layout()
        self.update()

    @pyqtSlot()
    def clear_blocks(self) -> None:
        """Immediately erase all rendered translation blocks while preserving active region state."""
        if not self._blocks and not self._prepared:
            return
        self._blocks = []
        self._prepared = []
        self.update()

    def clear_overlay(self, clear_region: bool = False) -> None:
        """Clear translated blocks and optionally clear the active region."""
        self._blocks = []
        self._prepared = []
        if clear_region:
            if self._region_border_timer.isActive():
                self._region_border_timer.stop()
            self._active_region = None
            self._show_region_border = False
        self.update()

    def _clamp_to_canvas(self, rect: QRect) -> QRect:
        canvas_w = max(1, self.width())
        canvas_h = max(1, self.height())
        x1 = max(0, min(canvas_w - 1, rect.left()))
        y1 = max(0, min(canvas_h - 1, rect.top()))
        x2 = max(x1 + 1, min(canvas_w, rect.left() + max(1, rect.width())))
        y2 = max(y1 + 1, min(canvas_h, rect.top() + max(1, rect.height())))
        return QRect(x1, y1, x2 - x1, y2 - y1)

    def _recompute_layout(self) -> None:
        """Compute strictly bounded non-overlapping rects, uniform font ceilings, and elided text."""
        self._prepared = []
        if not self._blocks:
            return

        canvas_w = self.width()
        canvas_h = self.height()
        if canvas_w <= 0 or canvas_h <= 0:
            return

        dpr = self._effective_dpr()
        origin = self.geometry().topLeft()
        is_region_mode = self._active_region is not None

        items: list[tuple[TranslatedBlock, QRect]] = []
        for block in self._blocks:
            text = (block.translated_text or "").strip()
            if not text:
                continue
            lx, ly, lw, lh = block.bbox.to_logical(dpr)
            local_rect = QRect(lx - origin.x(), ly - origin.y(), lw, lh)
            clamped = self._clamp_to_canvas(local_rect)
            if clamped.width() < 4 or clamped.height() < 4:
                continue
            items.append((block, clamped))

        if not items:
            return

        order = sorted(
            range(len(items)),
            key=lambda idx: (items[idx][1].top(), items[idx][1].left()),
        )
        ordered_items = [items[i] for i in order]
        placed_rects: list[QRect] = []

        for block, base_rect in ordered_items:
            text = block.translated_text.strip()
            rect = QRect(base_rect)

            # Strictly prevent overlap with any previously placed rect above (NEVER expand height!).
            for prev in placed_rects:
                if _horiz_overlap(rect, prev) and rect.intersects(prev):
                    if prev.top() <= rect.top():
                        new_top = prev.bottom() + 1 + NEIGHBOR_GAP_PX
                        if new_top < rect.bottom() - 4:
                            rect.setTop(new_top)

            pad_x, pad_y = _safe_padding(rect.width(), rect.height())
            inner_rect = QRect(
                rect.left() + pad_x,
                rect.top() + pad_y,
                max(1, rect.width() - 2 * pad_x),
                max(1, rect.height() - 2 * pad_y),
            )

            line_count = max(1, int(getattr(block, "line_count", 1) or 1))
            original_line_height = rect.height() / float(line_count)
            max_pt = max(MIN_MAX_FONT_SIZE, min(MAX_FONT_SIZE, int(original_line_height * 0.78)))

            best_size, display_text = _find_best_font_and_text(
                text=text,
                inner_w=inner_rect.width(),
                inner_h=inner_rect.height(),
                max_size=max_pt,
                min_size=MIN_FONT_SIZE,
            )

            if is_region_mode and line_count <= 2:
                alignment = Qt.AlignmentFlag.AlignCenter
            else:
                alignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

            fg_rgb = self._resolve_fg_color(block)
            placed_rects.append(rect)
            self._prepared.append(
                _PreparedBlock(
                    rect=rect,
                    inner_rect=inner_rect,
                    text=display_text,
                    font_px=best_size,
                    alignment=alignment,
                    bg_color=block.bg_color,
                    fg_color=fg_rgb,
                )
            )

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # 1. Draw brief (0.8s) confirmation border for REGION mode only while timer is active
        if self._show_region_border and self._active_region is not None and not self._active_region.isEmpty():
            origin = self.geometry().topLeft()
            local_region = self._active_region.translated(-origin.x(), -origin.y())
            border_rect = QRectF(local_region).adjusted(1.0, 1.0, -1.0, -1.0)
            pen = QPen(QColor(56, 189, 248, 210), 1.5)
            pen.setStyle(Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([6.0, 4.0])
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(border_rect, 6.0, 6.0)

        # 2. Draw translated overlay blocks with strict per-block clipping & crisp text outline
        if not self._prepared:
            painter.end()
            return

        is_region_mode = self._active_region is not None
        font = QFont("Segoe UI")

        for item in self._prepared:
            bg_r, bg_g, bg_b = item.bg_color
            fg_r, fg_g, fg_b = item.fg_color

            painter.save()
            painter.setClipRect(item.rect)

            if is_region_mode:
                if self._region_bg_style == "frosted_dark":
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(12, 16, 24, int(round(self._opacity * 0.72))))
                    painter.drawRoundedRect(QRectF(item.rect), FROSTED_BLOCK_RADIUS, FROSTED_BLOCK_RADIUS)
                    outline_px = STANDARD_OUTLINE_PX
                elif self._region_bg_style == "transparent_outline":
                    # Fully transparent background; bold contrasting outline around characters
                    outline_px = TRANSPARENT_OUTLINE_PX
                else:  # match_bg
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(bg_r, bg_g, bg_b, self._opacity))
                    painter.drawRoundedRect(QRectF(item.rect), BLOCK_RADIUS, BLOCK_RADIUS)
                    outline_px = STANDARD_OUTLINE_PX
            else:
                # FULLSCREEN mode: cleanly cover original document/web text with matched bg
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(bg_r, bg_g, bg_b, self._opacity))
                painter.drawRoundedRect(QRectF(item.rect), BLOCK_RADIUS, BLOCK_RADIUS)
                outline_px = STANDARD_OUTLINE_PX

            font.setPixelSize(item.font_px)
            painter.setFont(font)
            draw_flags = int(item.alignment | Qt.TextFlag.TextWordWrap)
            _draw_outlined_text(
                painter=painter,
                rect_f=QRectF(item.inner_rect),
                flags=draw_flags,
                text=item.text,
                fg_color=QColor(fg_r, fg_g, fg_b, 255),
                outline_color=_outline_color_for_fg(item.fg_color),
                outline_px=outline_px,
            )
            painter.restore()

        painter.end()
