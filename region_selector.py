from __future__ import annotations

from PyQt6.QtCore import QPoint, QRect, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QShowEvent,
)
from PyQt6.QtWidgets import QWidget

from overlay_canvas import apply_exclude_from_capture

MIN_SELECTION_SIZE = 12
DIM_OVERLAY_COLOR = QColor(15, 23, 42, 90)
SELECTION_BORDER_COLOR = QColor(56, 189, 248, 240)
PILL_BG_COLOR = QColor(15, 23, 42, 220)
PILL_BORDER_COLOR = QColor(56, 189, 248, 170)
PILL_TEXT_COLOR = QColor(248, 250, 252, 255)


class RegionSelector(QWidget):
    """Frameless fullscreen region picker with dim cutout and live W × H dimension pill."""

    region_selected = pyqtSignal(QRect)
    selection_cancelled = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dragging: bool = False
        self._origin: QPoint | None = None
        self._current: QPoint | None = None
        self.exclude_from_capture_ok: bool = False

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._sync_screen_geometry()

    def _sync_screen_geometry(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())

    def _reset_drag(self) -> None:
        self._dragging = False
        self._origin = None
        self._current = None

    def _current_selection_local(self) -> QRect | None:
        if not self._dragging or self._origin is None or self._current is None:
            return None
        rect = QRect(self._origin, self._current).normalized()
        return rect.intersected(self.rect())

    def _cancel_selection(self) -> None:
        self._reset_drag()
        self.hide()
        self.selection_cancelled.emit()

    def start_selection(self) -> None:
        """Reset state, sync to primary screen, show, and activate so Esc works reliably."""
        self._reset_drag()
        self._sync_screen_geometry()
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        self.update()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.exclude_from_capture_ok = apply_exclude_from_capture(int(self.winId()))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            event.accept()
            self._cancel_selection()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            self._cancel_selection()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            self._origin = pos
            self._current = pos
            self._dragging = True
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._current = event.position().toPoint()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._current = event.position().toPoint()
            sel_local = self._current_selection_local()
            self._reset_drag()
            event.accept()

            if (
                sel_local is not None
                and sel_local.width() >= MIN_SELECTION_SIZE
                and sel_local.height() >= MIN_SELECTION_SIZE
            ):
                origin = self.geometry().topLeft()
                logical_screen_rect = sel_local.translated(origin.x(), origin.y())
                self.hide()
                self.region_selected.emit(logical_screen_rect)
            else:
                self.update()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        full_rect = QRectF(self.rect())
        full_path = QPainterPath()
        full_path.addRect(full_rect)

        sel_rect = self._current_selection_local()
        if sel_rect is not None and sel_rect.width() > 0 and sel_rect.height() > 0:
            cutout_path = QPainterPath()
            cutout_path.addRect(QRectF(sel_rect))
            dim_path = full_path.subtracted(cutout_path)

            painter.fillPath(dim_path, DIM_OVERLAY_COLOR)

            # Crisp selection border
            border_pen = QPen(SELECTION_BORDER_COLOR, 2.0)
            border_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
            painter.setPen(border_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(sel_rect).adjusted(0.5, 0.5, -0.5, -0.5))

            # Subtle corner accent dots
            corner_r = 3.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 240))
            for cx, cy in (
                (sel_rect.left(), sel_rect.top()),
                (sel_rect.left() + sel_rect.width(), sel_rect.top()),
                (sel_rect.left(), sel_rect.top() + sel_rect.height()),
                (sel_rect.left() + sel_rect.width(), sel_rect.top() + sel_rect.height()),
            ):
                painter.drawEllipse(QRectF(cx - corner_r, cy - corner_r, corner_r * 2, corner_r * 2))

            # Live W × H pill label
            self._draw_size_pill(painter, sel_rect)
        else:
            painter.fillPath(full_path, DIM_OVERLAY_COLOR)
            self._draw_hint_pill(painter)

        painter.end()

    def _draw_size_pill(self, painter: QPainter, sel_rect: QRect) -> None:
        label = f"{sel_rect.width()} × {sel_rect.height()}"
        font = QFont("Segoe UI")
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.DemiBold)
        fm = QFontMetrics(font)

        pad_x = 10
        pad_y = 4
        pill_w = fm.horizontalAdvance(label) + pad_x * 2
        pill_h = fm.height() + pad_y * 2

        margin = 8
        px = sel_rect.left()
        py = sel_rect.top() - pill_h - margin
        if py < margin:
            py = sel_rect.top() + margin

        max_x = max(margin, self.width() - pill_w - margin)
        max_y = max(margin, self.height() - pill_h - margin)
        px = max(margin, min(max_x, px))
        py = max(margin, min(max_y, py))

        pill_rect = QRectF(float(px), float(py), float(pill_w), float(pill_h))
        radius = pill_h / 2.0

        painter.setPen(QPen(PILL_BORDER_COLOR, 1.0))
        painter.setBrush(PILL_BG_COLOR)
        painter.drawRoundedRect(pill_rect, radius, radius)

        painter.setFont(font)
        painter.setPen(PILL_TEXT_COLOR)
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)

    def _draw_hint_pill(self, painter: QPainter) -> None:
        hint = "Kéo chuột để chọn vùng dịch  •  Esc hoặc chuột phải để hủy"
        font = QFont("Segoe UI")
        font.setPixelSize(13)
        font.setWeight(QFont.Weight.Medium)
        fm = QFontMetrics(font)

        pad_x = 16
        pad_y = 7
        pill_w = fm.horizontalAdvance(hint) + pad_x * 2
        pill_h = fm.height() + pad_y * 2

        px = max(12, (self.width() - pill_w) // 2)
        py = 24
        pill_rect = QRectF(float(px), float(py), float(pill_w), float(pill_h))
        radius = pill_h / 2.0

        painter.setPen(QPen(PILL_BORDER_COLOR, 1.0))
        painter.setBrush(PILL_BG_COLOR)
        painter.drawRoundedRect(pill_rect, radius, radius)

        painter.setFont(font)
        painter.setPen(PILL_TEXT_COLOR)
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, hint)
