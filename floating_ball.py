from __future__ import annotations

import ctypes
import math
import sys
import time
from ctypes import wintypes

from PyQt6.QtCore import (
    QEasingCurve,
    QParallelAnimationGroup,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QFont,
    QHideEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QRadialGradient,
    QShowEvent,
)
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from models import SourceLang, VALID_APP_MODES, VALID_REGION_BG_STYLES, VALID_TEXT_COLOR_MODES

_TEXT_COLOR_SWATCHES: tuple[tuple[str, str, str, str], ...] = (
    ("original", "A", "qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #f8fafc,stop:0.5 #fef08a,stop:1 #bae6fd)", "Màu chữ: Tự động (theo màu chữ gốc)"),
    ("white", "", "#FFFFFF", "Màu chữ: Trắng (#FFFFFF)"),
    ("yellow", "", "#FFE066", "Màu chữ: Vàng (#FFE066)"),
    ("cyan", "", "#67E8F9", "Màu chữ: Xanh ngọc (#67E8F9)"),
    ("black", "", "#111827", "Màu chữ: Đen (#111827)"),
)

_REGION_BG_CYCLE: tuple[tuple[str, str, str], ...] = (
    ("frosted_dark", "Nền mờ dịu", "Nền tối mờ đồng nhất, không nhảy màu theo cảnh phim"),
    ("transparent_outline", "Trong suốt", "Trong suốt hoàn toàn, chỉ vẽ chữ có viền đậm 2.2px"),
    ("match_bg", "Khớp nền gốc", "Tự khớp màu nền gốc của vùng chọn"),
)

WDA_EXCLUDEFROMCAPTURE = 0x00000011


def _apply_exclude_from_capture(hwnd: int) -> bool:
    """Prevent Windows screen-capture APIs (mss / DXGI / BitBlt) from capturing this window."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        fn = user32.SetWindowDisplayAffinity
        fn.argtypes = [wintypes.HWND, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        return bool(fn(wintypes.HWND(int(hwnd)), wintypes.DWORD(WDA_EXCLUDEFROMCAPTURE)))
    except Exception:
        return False


def _lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor(
        int(round(c1.red() + (c2.red() - c1.red()) * t)),
        int(round(c1.green() + (c2.green() - c1.green()) * t)),
        int(round(c1.blue() + (c2.blue() - c1.blue()) * t)),
        int(round(c1.alpha() + (c2.alpha() - c1.alpha()) * t)),
    )


class _FrostedMenu(QMenu):
    """Light frosted-glass context menu excluded from screen capture."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setStyleSheet(
            """
            QMenu {
                background-color: rgba(255, 255, 255, 242);
                border: 1px solid rgba(203, 213, 225, 220);
                border-radius: 12px;
                padding: 6px;
                color: #1e293b;
                font-family: "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QMenu::item {
                padding: 8px 16px;
                border-radius: 8px;
                background-color: transparent;
                color: #1e293b;
            }
            QMenu::item:selected {
                background-color: rgba(14, 165, 233, 28);
                color: #0f172a;
            }
            QMenu::separator {
                height: 1px;
                background-color: rgba(226, 232, 240, 220);
                margin: 4px 10px;
            }
            """
        )

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        _apply_exclude_from_capture(int(self.winId()))


class _LanguagePopup(QWidget):
    """Sleek frosted-white glass popup for choosing source language, quick overlay style, or settings."""

    language_selected = pyqtSignal(object)  # SourceLang
    text_color_selected = pyqtSignal(str)
    region_bg_style_selected = pyqtSignal(str)
    app_mode_selected = pyqtSignal(str)
    settings_clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._current_lang: SourceLang = SourceLang.ZH
        self._api_key_warning: bool = False
        self._text_color_mode: str = "original"
        self._region_bg_style: str = "frosted_dark"
        self._app_mode: str = "movie"
        self._lang_buttons: dict[SourceLang, QPushButton] = {}
        self._color_buttons: dict[str, QPushButton] = {}
        self.last_hidden_at: float = 0.0
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)

        self._card = QFrame(self)
        self._card.setObjectName("langPopupCard")
        self._card.setStyleSheet(
            """
            QFrame#langPopupCard {
                background-color: rgba(255, 255, 255, 244);
                border: 1px solid rgba(226, 232, 240, 235);
                border-radius: 14px;
            }
            """
        )
        shadow = QGraphicsDropShadowEffect(self._card)
        shadow.setBlurRadius(22)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(15, 23, 42, 42))
        self._card.setGraphicsEffect(shadow)

        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(8, 8, 8, 8)
        card_layout.setSpacing(4)

        title = QLabel("Ngôn ngữ nguồn", self._card)
        title.setStyleSheet(
            """
            QLabel {
                color: #64748b;
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
                font-weight: 600;
                padding: 2px 10px 4px 10px;
                background: transparent;
            }
            """
        )
        card_layout.addWidget(title)

        for lang in (SourceLang.ZH, SourceLang.JA, SourceLang.EN):
            btn = QPushButton(self._card)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.clicked.connect(lambda _checked=False, l=lang: self._on_lang_clicked(l))
            card_layout.addWidget(btn)
            self._lang_buttons[lang] = btn

        style_divider = QFrame(self._card)
        style_divider.setFixedHeight(1)
        style_divider.setStyleSheet("background-color: rgba(226, 232, 240, 220); border: none;")
        card_layout.addWidget(style_divider)

        # Quick text color picker row (5 compact circular swatches)
        color_row_widget = QWidget(self._card)
        color_row_widget.setStyleSheet("background: transparent;")
        color_row = QHBoxLayout(color_row_widget)
        color_row.setContentsMargins(8, 3, 8, 2)
        color_row.setSpacing(6)

        color_lbl = QLabel("Màu chữ", color_row_widget)
        color_lbl.setStyleSheet(
            'QLabel { color: #64748b; font-family: "Segoe UI", sans-serif; font-size: 11px; font-weight: 600; background: transparent; }'
        )
        color_row.addWidget(color_lbl)
        color_row.addStretch(1)

        for mode_key, label_txt, _fill, tooltip_txt in _TEXT_COLOR_SWATCHES:
            cbtn = QPushButton(label_txt, color_row_widget)
            cbtn.setFixedSize(22, 22)
            cbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            cbtn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            cbtn.setToolTip(tooltip_txt)
            cbtn.clicked.connect(lambda _checked=False, m=mode_key: self._on_color_clicked(m))
            color_row.addWidget(cbtn)
            self._color_buttons[mode_key] = cbtn

        card_layout.addWidget(color_row_widget)

        # Quick app mode toggle (Movie Mode <-> Game Mode)
        self._mode_toggle_btn = QPushButton(self._card)
        self._mode_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mode_toggle_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mode_toggle_btn.clicked.connect(self._on_mode_toggle_clicked)
        card_layout.addWidget(self._mode_toggle_btn)

        # Quick region background toggle pill (Nền mờ dịu / Trong suốt / Khớp nền gốc)
        self._bg_toggle_btn = QPushButton(self._card)
        self._bg_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bg_toggle_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._bg_toggle_btn.clicked.connect(self._on_bg_toggle_clicked)
        card_layout.addWidget(self._bg_toggle_btn)

        divider = QFrame(self._card)
        divider.setFixedHeight(1)
        divider.setStyleSheet("background-color: rgba(226, 232, 240, 220); border: none;")
        card_layout.addWidget(divider)

        self._settings_btn = QPushButton(self._card)
        self._settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._settings_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._settings_btn.clicked.connect(self._on_settings_clicked)

        settings_inner = QHBoxLayout(self._settings_btn)
        settings_inner.setContentsMargins(10, 0, 10, 0)
        settings_inner.setSpacing(8)

        self._settings_label = QLabel("⚙ Cài đặt", self._settings_btn)
        self._settings_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._settings_label.setStyleSheet(
            """
            QLabel {
                color: #1e293b;
                font-family: "Segoe UI", sans-serif;
                font-size: 13px;
                font-weight: 500;
                background: transparent;
            }
            """
        )
        settings_inner.addWidget(self._settings_label)
        settings_inner.addStretch(1)

        self._warn_dot = QLabel(self._settings_btn)
        self._warn_dot.setFixedSize(8, 8)
        self._warn_dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._warn_dot.setStyleSheet(
            "background-color: #f59e0b; border-radius: 4px; border: 1px solid #ffffff;"
        )
        settings_inner.addWidget(self._warn_dot)

        self._settings_btn.setFixedHeight(34)
        self._settings_btn.setStyleSheet(
            """
            QPushButton {
                background-color: transparent;
                border: none;
                border-radius: 8px;
                text-align: left;
            }
            QPushButton:hover {
                background-color: rgba(14, 165, 233, 24);
            }
            """
        )
        card_layout.addWidget(self._settings_btn)

        self._warn_hint = QLabel("Chưa có API Key — thêm khóa AI để dịch mượt hơn", self._card)
        self._warn_hint.setWordWrap(True)
        self._warn_hint.setStyleSheet(
            """
            QLabel {
                color: #b45309;
                background-color: rgba(254, 243, 199, 190);
                border: 1px solid rgba(252, 211, 77, 180);
                border-radius: 8px;
                padding: 5px 8px;
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
            }
            """
        )
        card_layout.addWidget(self._warn_hint)

        outer.addWidget(self._card)
        self.setFixedWidth(238)
        self._refresh_styles()

    def set_state(
        self,
        current_lang: SourceLang,
        api_key_warning: bool,
        text_color_mode: str | None = None,
        region_bg_style: str | None = None,
        app_mode: str | None = None,
    ) -> None:
        self._current_lang = SourceLang.from_value(current_lang)
        self._api_key_warning = bool(api_key_warning)
        if text_color_mode is not None and text_color_mode in VALID_TEXT_COLOR_MODES:
            self._text_color_mode = text_color_mode
        if region_bg_style is not None and region_bg_style in VALID_REGION_BG_STYLES:
            self._region_bg_style = region_bg_style
        if app_mode is not None and app_mode in VALID_APP_MODES:
            self._app_mode = app_mode
        self._refresh_styles()

    def _refresh_styles(self) -> None:
        for lang, btn in self._lang_buttons.items():
            selected = lang == self._current_lang
            prefix = "✓  " if selected else "     "
            btn.setText(f"{prefix}{lang.display_name}")
            if selected:
                btn.setStyleSheet(
                    """
                    QPushButton {
                        background-color: rgba(16, 185, 129, 28);
                        color: #065f46;
                        border: 1px solid rgba(16, 185, 129, 90);
                        border-radius: 8px;
                        padding: 7px 10px;
                        text-align: left;
                        font-family: "Segoe UI", sans-serif;
                        font-size: 13px;
                        font-weight: 600;
                    }
                    QPushButton:hover {
                        background-color: rgba(16, 185, 129, 42);
                    }
                    """
                )
            else:
                btn.setStyleSheet(
                    """
                    QPushButton {
                        background-color: transparent;
                        color: #1e293b;
                        border: 1px solid transparent;
                        border-radius: 8px;
                        padding: 7px 10px;
                        text-align: left;
                        font-family: "Segoe UI", sans-serif;
                        font-size: 13px;
                        font-weight: 500;
                    }
                    QPushButton:hover {
                        background-color: rgba(14, 165, 233, 24);
                        color: #0f172a;
                    }
                    """
                )

        for mode_key, _label_txt, fill_css, _tooltip_txt in _TEXT_COLOR_SWATCHES:
            cbtn = self._color_buttons.get(mode_key)
            if cbtn is None:
                continue
            active = mode_key == self._text_color_mode
            border_css = "2px solid #0ea5e9" if active else "1px solid rgba(148, 163, 184, 210)"
            text_css = "#0f172a" if mode_key != "black" else "#f8fafc"
            cbtn.setStyleSheet(
                f"""
                QPushButton {{
                    background: {fill_css};
                    color: {text_css};
                    border: {border_css};
                    border-radius: 11px;
                    font-family: "Segoe UI", sans-serif;
                    font-size: 10px;
                    font-weight: 700;
                    padding: 0px;
                }}
                QPushButton:hover {{
                    border: 2px solid #0284c7;
                }}
                """
            )

        if self._app_mode == "game":
            self._mode_toggle_btn.setText("🎮 Chế độ: Game Mode (HUD)")
            self._mode_toggle_btn.setToolTip(
                "Đang ở Game Mode (tách dòng HUD, chống nháy, bảo vệ nút bấm). Nhấn hoặc bấm Ctrl+Alt+G để về Movie Mode."
            )
            self._mode_toggle_btn.setStyleSheet(
                """
                QPushButton {
                    background-color: rgba(16, 185, 129, 28);
                    color: #065f46;
                    border: 1px solid rgba(16, 185, 129, 120);
                    border-radius: 8px;
                    padding: 5px 10px;
                    text-align: left;
                    font-family: "Segoe UI", sans-serif;
                    font-size: 11.5px;
                    font-weight: 700;
                }
                QPushButton:hover {
                    background-color: rgba(16, 185, 129, 44);
                }
                """
            )
        else:
            self._mode_toggle_btn.setText("🎬 Chế độ: Movie Mode (Phim)")
            self._mode_toggle_btn.setToolTip(
                "Đang ở Movie Mode (mặc định xem phim/phụ đề). Nhấn hoặc bấm Ctrl+Alt+G để chuyển sang Game Mode."
            )
            self._mode_toggle_btn.setStyleSheet(
                """
                QPushButton {
                    background-color: rgba(224, 242, 254, 220);
                    color: #0369a1;
                    border: 1px solid rgba(125, 211, 252, 210);
                    border-radius: 8px;
                    padding: 5px 10px;
                    text-align: left;
                    font-family: "Segoe UI", sans-serif;
                    font-size: 11.5px;
                    font-weight: 700;
                }
                QPushButton:hover {
                    background-color: rgba(186, 230, 253, 235);
                }
                """
            )

        bg_label = "Nền mờ dịu"
        bg_tip = "Nền vùng dịch (Nhấn để chuyển)"
        for style_key, label_txt, tip_txt in _REGION_BG_CYCLE:
            if style_key == self._region_bg_style:
                bg_label = label_txt
                bg_tip = f"{tip_txt} (Nhấn để chuyển)"
                break
        self._bg_toggle_btn.setText(f"Nền vùng: {bg_label}")
        self._bg_toggle_btn.setToolTip(bg_tip)
        self._bg_toggle_btn.setStyleSheet(
            """
            QPushButton {
                background-color: rgba(241, 245, 249, 230);
                color: #334155;
                border: 1px solid rgba(203, 213, 225, 210);
                border-radius: 8px;
                padding: 5px 10px;
                text-align: left;
                font-family: "Segoe UI", sans-serif;
                font-size: 11.5px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(14, 165, 233, 24);
                border-color: rgba(14, 165, 233, 130);
                color: #0369a1;
            }
            """
        )

        self._warn_dot.setVisible(self._api_key_warning)
        self._warn_hint.setVisible(self._api_key_warning)
        self.adjustSize()

    def _on_lang_clicked(self, lang: SourceLang) -> None:
        self._current_lang = lang
        self._refresh_styles()
        self.hide()
        self.language_selected.emit(lang)

    def _on_color_clicked(self, mode: str) -> None:
        if mode not in VALID_TEXT_COLOR_MODES:
            return
        self._text_color_mode = mode
        self._refresh_styles()
        self.text_color_selected.emit(mode)

    def _on_mode_toggle_clicked(self) -> None:
        next_mode = "movie" if self._app_mode == "game" else "game"
        self._app_mode = next_mode
        self._refresh_styles()
        self.app_mode_selected.emit(next_mode)

    def _on_bg_toggle_clicked(self) -> None:
        order = [entry[0] for entry in _REGION_BG_CYCLE]
        try:
            idx = order.index(self._region_bg_style)
        except ValueError:
            idx = 0
        next_style = order[(idx + 1) % len(order)]
        self._region_bg_style = next_style
        self._refresh_styles()
        self.region_bg_style_selected.emit(next_style)

    def _on_settings_clicked(self) -> None:
        self.hide()
        self.settings_clicked.emit()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        _apply_exclude_from_capture(int(self.winId()))

    def hideEvent(self, event: QHideEvent) -> None:
        self.last_hidden_at = time.monotonic()
        super().hideEvent(event)


class _SatelliteCircleCanvas(QWidget):
    """Inner painted frosted-white circular disc for a satellite button."""

    def __init__(self, kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = kind  # "lang" | "region" | "fullscreen"
        self.badge_text = "中"
        self.show_warning_dot = False
        self.hovered = False
        self.pressed = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(1.5, 1.5, self.width() - 3.0, self.height() - 3.0)

        # Frosted white glass fill
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        if self.pressed:
            grad.setColorAt(0.0, QColor(241, 245, 249, 238))
            grad.setColorAt(1.0, QColor(226, 232, 240, 232))
        elif self.hovered:
            grad.setColorAt(0.0, QColor(255, 255, 255, 248))
            grad.setColorAt(1.0, QColor(238, 248, 255, 238))
        else:
            grad.setColorAt(0.0, QColor(255, 255, 255, 236))
            grad.setColorAt(1.0, QColor(244, 248, 255, 220))

        painter.setBrush(grad)
        border_color = QColor(14, 165, 233, 185) if self.hovered else QColor(255, 255, 255, 245)
        painter.setPen(QPen(border_color, 1.5))
        painter.drawEllipse(rect)

        # Subtle outer hairline for bright backgrounds
        outer_pen = QPen(QColor(203, 213, 225, 195), 0.9)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(outer_pen)
        painter.drawEllipse(rect.adjusted(-0.5, -0.5, 0.5, 0.5))

        # Subtle top glass specular highlight
        highlight_rect = QRectF(rect.x() + 6, rect.y() + 3, rect.width() - 12, rect.height() * 0.42)
        hl_grad = QLinearGradient(highlight_rect.topLeft(), highlight_rect.bottomLeft())
        hl_grad.setColorAt(0.0, QColor(255, 255, 255, 170))
        hl_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(hl_grad)
        painter.drawEllipse(highlight_rect)

        icon_color = QColor("#0284c7") if self.hovered else QColor("#1e293b")
        cx = self.width() / 2.0
        cy = self.height() / 2.0

        if self.kind == "lang":
            font = QFont("Segoe UI", 11 if len(self.badge_text) > 1 else 13)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(icon_color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.badge_text)

            if self.show_warning_dot:
                dot_r = 4.2
                dot_center = QPointF(rect.right() - 7.0, rect.top() + 7.0)
                painter.setPen(QPen(QColor(255, 255, 255, 245), 1.6))
                painter.setBrush(QColor("#f59e0b"))
                painter.drawEllipse(dot_center, dot_r, dot_r)

        elif self.kind == "region":
            pen = QPen(icon_color, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            s = 8.5  # half size of crop box
            arm = 5.0
            # Top-left corner
            painter.drawLine(QPointF(cx - s, cy - s + arm), QPointF(cx - s, cy - s))
            painter.drawLine(QPointF(cx - s, cy - s), QPointF(cx - s + arm, cy - s))
            # Top-right corner
            painter.drawLine(QPointF(cx + s - arm, cy - s), QPointF(cx + s, cy - s))
            painter.drawLine(QPointF(cx + s, cy - s), QPointF(cx + s, cy - s + arm))
            # Bottom-left corner
            painter.drawLine(QPointF(cx - s, cy + s - arm), QPointF(cx - s, cy + s))
            painter.drawLine(QPointF(cx - s, cy + s), QPointF(cx - s + arm, cy + s))
            # Bottom-right corner
            painter.drawLine(QPointF(cx + s - arm, cy + s), QPointF(cx + s, cy + s))
            painter.drawLine(QPointF(cx + s, cy + s), QPointF(cx + s, cy + s - arm))

            # Subtle dashed inner frame
            inner_pen = QPen(QColor(icon_color.red(), icon_color.green(), icon_color.blue(), 120), 1.2, Qt.PenStyle.DashLine)
            painter.setPen(inner_pen)
            painter.drawRect(QRectF(cx - 4.2, cy - 4.2, 8.4, 8.4))

        elif self.kind == "fullscreen":
            pen = QPen(icon_color, 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            # Monitor frame
            screen_rect = QRectF(cx - 9.5, cy - 8.0, 19.0, 12.8)
            painter.drawRoundedRect(screen_rect, 2.5, 2.5)
            # Stand stem & base
            painter.drawLine(QPointF(cx, cy + 5.0), QPointF(cx, cy + 7.8))
            painter.drawLine(QPointF(cx - 4.5, cy + 7.8), QPointF(cx + 4.5, cy + 7.8))
            # Tiny expand chevrons inside top-right & bottom-left of screen
            inner_pen = QPen(icon_color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(inner_pen)
            # Top-right arrow
            painter.drawLine(QPointF(cx + 2.5, cy - 5.2), QPointF(cx + 6.2, cy - 5.2))
            painter.drawLine(QPointF(cx + 6.2, cy - 5.2), QPointF(cx + 6.2, cy - 1.5))
            # Bottom-left arrow
            painter.drawLine(QPointF(cx - 6.2, cy - 1.2), QPointF(cx - 6.2, cy + 2.0))
            painter.drawLine(QPointF(cx - 6.2, cy + 2.0), QPointF(cx - 2.5, cy + 2.0))

        painter.end()


class _SatelliteButton(QWidget):
    """Floating 46x46 frosted-glass satellite button inside a 60x60 shadow container."""

    clicked = pyqtSignal()

    CONTAINER_SIZE = 60
    CIRCLE_SIZE = 46

    def __init__(self, kind: str, tooltip: str, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(self.CONTAINER_SIZE, self.CONTAINER_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(tooltip)

        margin = (self.CONTAINER_SIZE - self.CIRCLE_SIZE) // 2
        self._canvas = _SatelliteCircleCanvas(kind, self)
        self._canvas.setGeometry(margin, margin, self.CIRCLE_SIZE, self.CIRCLE_SIZE)

        shadow = QGraphicsDropShadowEffect(self._canvas)
        shadow.setBlurRadius(14)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(15, 23, 42, 42))
        self._canvas.setGraphicsEffect(shadow)

    def set_badge_text(self, text: str) -> None:
        self._canvas.badge_text = text
        self._canvas.update()

    def set_warning_dot(self, show: bool) -> None:
        self._canvas.show_warning_dot = bool(show)
        self._canvas.update()

    def enterEvent(self, event) -> None:
        self._canvas.hovered = True
        self._canvas.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._canvas.hovered = False
        self._canvas.pressed = False
        self._canvas.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._canvas.pressed = True
            self._canvas.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            was_pressed = self._canvas.pressed
            self._canvas.pressed = False
            self._canvas.update()
            if was_pressed and self.rect().contains(event.position().toPoint()):
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        _apply_exclude_from_capture(int(self.winId()))


class _MainBallCanvas(QWidget):
    """Inner painted 54x54 frosted-glass sphere with status ring and crisp vector icon."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.expanded = False
        self.hovered = False
        self.pressed = False
        self.status = "idle"
        self.busy_phase = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def _status_ring_color(self) -> QColor:
        if self.status == "active":
            return QColor("#10b981")
        if self.status == "paused":
            return QColor("#f59e0b")
        if self.status == "busy":
            t = 0.5 * (1.0 + math.sin(self.busy_phase))
            return _lerp_color(QColor("#0ea5e9"), QColor("#10b981"), t)
        return QColor("#cbd5e1")

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(2.0, 2.0, self.width() - 4.0, self.height() - 4.0)

        # Translucent frosted white glass body
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        if self.pressed:
            grad.setColorAt(0.0, QColor(244, 247, 252, 232))
            grad.setColorAt(1.0, QColor(232, 238, 248, 224))
        elif self.hovered:
            grad.setColorAt(0.0, QColor(255, 255, 255, 242))
            grad.setColorAt(1.0, QColor(242, 249, 255, 232))
        else:
            grad.setColorAt(0.0, QColor(255, 255, 255, 232))
            grad.setColorAt(1.0, QColor(246, 250, 255, 220))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawEllipse(rect)

        # Subtle luminous inner radial sheen
        inner_glow = QRadialGradient(
            QPointF(rect.center().x(), rect.top() + rect.height() * 0.25),
            rect.width() * 0.6,
        )
        inner_glow.setColorAt(0.0, QColor(255, 255, 255, 195))
        inner_glow.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setBrush(inner_glow)
        painter.drawEllipse(rect.adjusted(3.0, 2.5, -3.0, -rect.height() * 0.38))

        # Luminous crisp white inner border
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 245), 1.4))
        painter.drawEllipse(rect.adjusted(1.5, 1.5, -1.5, -1.5))

        # Status ring around perimeter
        ring_color = self._status_ring_color()
        ring_width = 2.6
        if self.status == "busy":
            pulse = 0.5 * (1.0 + math.sin(self.busy_phase))
            ring_width = 2.4 + 0.8 * pulse
            halo_color = QColor(ring_color.red(), ring_color.green(), ring_color.blue(), int(45 + 45 * pulse))
            painter.setPen(QPen(halo_color, ring_width + 2.2))
            painter.drawEllipse(rect)

        painter.setPen(QPen(ring_color, ring_width))
        painter.drawEllipse(rect)

        # Center vector icon in crisp slate #1e293b
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        icon_color = QColor("#1e293b")

        if self.expanded:
            pen = QPen(icon_color, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            r = 6.8
            painter.drawLine(QPointF(cx - r, cy - r), QPointF(cx + r, cy + r))
            painter.drawLine(QPointF(cx + r, cy - r), QPointF(cx - r, cy + r))
        else:
            self._draw_translate_glyph(painter, cx, cy, icon_color)

        painter.end()

    def _draw_translate_glyph(self, painter: QPainter, cx: float, cy: float, color: QColor) -> None:
        """Draw a crisp modern vector '文' translate glyph."""
        pen = QPen(color, 2.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        # Top short vertical accent stroke of 文
        painter.drawLine(QPointF(cx, cy - 9.8), QPointF(cx, cy - 6.6))

        # Horizontal crossbar
        painter.drawLine(QPointF(cx - 8.6, cy - 5.2), QPointF(cx + 8.6, cy - 5.2))

        # Sweeping left-to-bottom-left curve from right-of-center
        left_leg = QPainterPath()
        left_leg.moveTo(QPointF(cx + 4.4, cy - 5.0))
        left_leg.quadTo(QPointF(cx + 1.8, cy + 4.0), QPointF(cx - 8.2, cy + 8.8))
        painter.drawPath(left_leg)

        # Sweeping right-to-bottom-right curve from left-of-center
        right_leg = QPainterPath()
        right_leg.moveTo(QPointF(cx - 4.4, cy - 2.6))
        right_leg.quadTo(QPointF(cx - 0.8, cy + 3.8), QPointF(cx + 8.4, cy + 8.8))
        painter.drawPath(right_leg)


class FloatingBall(QWidget):
    """Draggable light frosted-glass floating ball with animated 3-button radial menu."""

    language_changed = pyqtSignal(object)  # SourceLang
    text_color_mode_changed = pyqtSignal(str)
    region_bg_style_changed = pyqtSignal(str)
    app_mode_changed = pyqtSignal(str)
    region_mode_requested = pyqtSignal()
    fullscreen_mode_requested = pyqtSignal()
    settings_requested = pyqtSignal()
    pause_toggled = pyqtSignal()
    local_mode_toggled = pyqtSignal(bool)
    exit_requested = pyqtSignal()

    CONTAINER_SIZE = 70
    BALL_SIZE = 54
    RADIAL_RADIUS = 76
    DRAG_THRESHOLD_PX = 5

    def __init__(
        self,
        initial_lang: SourceLang = SourceLang.ZH,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            parent,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(self.CONTAINER_SIZE, self.CONTAINER_SIZE)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._current_lang: SourceLang = SourceLang.from_value(initial_lang)
        self._status: str = "idle"
        self._api_key_warning: bool = False
        self._expanded: bool = False
        self._use_local_mode: bool = False
        self._text_color_mode: str = "original"
        self._region_bg_style: str = "frosted_dark"
        self._app_mode: str = "movie"
        self._source_label: str = "Chưa kích hoạt"
        self._requests_today: int = 0

        # Drag state
        self._pressing: bool = False
        self._dragging: bool = False
        self._press_global_pos: QPoint = QPoint()
        self._press_window_pos: QPoint = QPoint()

        # Inner frosted glass ball with soft drop shadow
        margin = (self.CONTAINER_SIZE - self.BALL_SIZE) // 2
        self._canvas = _MainBallCanvas(self)
        self._canvas.setGeometry(margin, margin, self.BALL_SIZE, self.BALL_SIZE)

        shadow = QGraphicsDropShadowEffect(self._canvas)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(15, 23, 42, 46))
        self._canvas.setGraphicsEffect(shadow)

        # Busy breathing pulse timer (only active in "busy" state)
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(33)
        self._busy_timer.timeout.connect(self._on_busy_tick)

        # Satellite buttons
        self._btn_lang = _SatelliteButton("lang", self._lang_tooltip())
        self._btn_region = _SatelliteButton("region", "Dịch vùng chọn (Quét & dịch khung chọn)")
        self._btn_fullscreen = _SatelliteButton("fullscreen", "Dịch toàn màn hình")
        self._satellites = [self._btn_lang, self._btn_region, self._btn_fullscreen]

        self._btn_lang.set_badge_text(self._current_lang.badge_text)
        self._btn_lang.clicked.connect(self._on_lang_button_clicked)
        self._btn_region.clicked.connect(self._on_region_clicked)
        self._btn_fullscreen.clicked.connect(self._on_fullscreen_clicked)

        # Language popup
        self._lang_popup = _LanguagePopup()
        self._lang_popup.set_state(
            self._current_lang,
            self._api_key_warning,
            self._text_color_mode,
            self._region_bg_style,
            self._app_mode,
        )
        self._lang_popup.language_selected.connect(self._on_popup_language_selected)
        self._lang_popup.text_color_selected.connect(self._on_popup_text_color_selected)
        self._lang_popup.region_bg_style_selected.connect(self._on_popup_region_bg_style_selected)
        self._lang_popup.app_mode_selected.connect(self._on_popup_app_mode_selected)
        self._lang_popup.settings_clicked.connect(self._on_popup_settings_clicked)

        # Radial menu animation group
        self._anim_group: QParallelAnimationGroup | None = None

        self._update_main_tooltip()
        self._place_initial_position()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_language(self, lang: SourceLang) -> None:
        self._current_lang = SourceLang.from_value(lang)
        self._btn_lang.set_badge_text(self._current_lang.badge_text)
        self._btn_lang.setToolTip(self._lang_tooltip())
        self._lang_popup.set_state(
            self._current_lang,
            self._api_key_warning,
            self._text_color_mode,
            self._region_bg_style,
            self._app_mode,
        )
        self._update_main_tooltip()

    def set_text_color_mode(self, mode: str) -> None:
        normalized = str(mode or "original").strip().lower()
        if normalized not in VALID_TEXT_COLOR_MODES:
            normalized = "original"
        self._text_color_mode = normalized
        self._lang_popup.set_state(
            self._current_lang,
            self._api_key_warning,
            self._text_color_mode,
            self._region_bg_style,
            self._app_mode,
        )

    def set_region_bg_style(self, style: str) -> None:
        normalized = str(style or "frosted_dark").strip().lower()
        if normalized not in VALID_REGION_BG_STYLES:
            normalized = "frosted_dark"
        self._region_bg_style = normalized
        self._lang_popup.set_state(
            self._current_lang,
            self._api_key_warning,
            self._text_color_mode,
            self._region_bg_style,
            self._app_mode,
        )

    def set_app_mode(self, mode: str) -> None:
        normalized = str(mode or "movie").strip().lower()
        if normalized not in VALID_APP_MODES:
            normalized = "movie"
        self._app_mode = normalized
        self._lang_popup.set_state(
            self._current_lang,
            self._api_key_warning,
            self._text_color_mode,
            self._region_bg_style,
            self._app_mode,
        )
        self._update_main_tooltip()

    def set_status(self, status: str) -> None:
        normalized = str(status or "idle").strip().lower()
        if normalized not in ("idle", "active", "paused", "busy"):
            normalized = "idle"
        self._status = normalized
        self._canvas.status = normalized
        if normalized == "busy":
            if not self._busy_timer.isActive():
                self._busy_timer.start()
        else:
            if self._busy_timer.isActive():
                self._busy_timer.stop()
            self._canvas.busy_phase = 0.0
        self._update_main_tooltip()
        self._canvas.update()

    def set_api_key_warning(self, show_warning: bool) -> None:
        self._api_key_warning = bool(show_warning)
        self._btn_lang.set_warning_dot(self._api_key_warning)
        self._lang_popup.set_state(self._current_lang, self._api_key_warning)

    def set_local_mode(self, enabled: bool) -> None:
        self._use_local_mode = bool(enabled)
        self._update_main_tooltip()

    def set_runtime_info(self, source_label: str, requests_today: int) -> None:
        if source_label:
            self._source_label = str(source_label)
        try:
            self._requests_today = max(0, int(requests_today))
        except (TypeError, ValueError):
            self._requests_today = 0
        self._update_main_tooltip()

    def collapse_menu(self) -> None:
        if self._lang_popup.isVisible():
            self._lang_popup.hide()
        if not self._expanded:
            for sat in self._satellites:
                sat.hide()
            return
        self._expanded = False
        self._canvas.expanded = False
        self._canvas.update()
        self._update_main_tooltip()
        self._animate_satellites(expand=False)

    def hide_completely(self) -> None:
        """Immediately collapse and hide the ball, all 3 satellites, and any open popup."""
        if self._anim_group is not None:
            self._anim_group.stop()
            self._anim_group.deleteLater()
            self._anim_group = None
        if self._lang_popup.isVisible():
            self._lang_popup.hide()
        self._expanded = False
        self._canvas.expanded = False
        self._canvas.pressed = False
        self._canvas.hovered = False
        self._canvas.update()
        for sat in self._satellites:
            sat.hide()
        self.hide()

    def show_ball(self) -> None:
        """Restore the floating ball at its previous position in collapsed state."""
        if self._anim_group is not None:
            self._anim_group.stop()
            self._anim_group.deleteLater()
            self._anim_group = None
        self._expanded = False
        self._canvas.expanded = False
        self._canvas.update()
        self._lang_popup.hide()
        for sat in self._satellites:
            sat.hide()
        self.show()
        self.raise_()

    def toggle_visibility(self) -> None:
        """Toggle floating ball visibility (bound to Ctrl + Alt + H)."""
        if self.isVisible():
            self.hide_completely()
        else:
            self.show_ball()

    def close_all(self) -> None:
        if self._busy_timer.isActive():
            self._busy_timer.stop()
        if self._anim_group is not None:
            self._anim_group.stop()
            self._anim_group.deleteLater()
            self._anim_group = None
        self._expanded = False
        self._lang_popup.hide()
        self._lang_popup.close()
        for sat in self._satellites:
            sat.hide()
            sat.close()
        self.hide()
        self.close()

    # ------------------------------------------------------------------
    # Internals: positioning, animation, events
    # ------------------------------------------------------------------

    def _lang_tooltip(self) -> str:
        return f"Ngôn ngữ nguồn: {self._current_lang.display_name} (Nhấn để đổi)"

    def _update_main_tooltip(self) -> None:
        status_labels = {
            "idle": "Sẵn sàng",
            "active": "Đang dịch trực tiếp",
            "paused": "Đang tạm ngưng",
            "busy": "Đang xử lý dịch...",
        }
        app_mode_text = (
            "Game Mode (Chơi game HUD)"
            if self._app_mode == "game"
            else "Movie Mode (Xem phim)"
        )
        ai_source_text = (
            "Ollama Local (Không giới hạn)"
            if self._use_local_mode
            else "Cloud AI"
        )
        action_hint = "Nhấn để đóng menu" if self._expanded else "Nhấn để mở menu dịch • Kéo để di chuyển"
        self.setToolTip(
            f"LumenTrans ({status_labels.get(self._status, 'Sẵn sàng')})\n"
            f"Chế độ: {app_mode_text}\n"
            f"Nguồn AI: {ai_source_text} ({self._source_label})\n"
            f"Request hôm nay: {self._requests_today}\n"
            f"Ngôn ngữ: {self._current_lang.display_name}\n"
            f"{action_hint}\n"
            f"Phím tắt:\n"
            f"• Ctrl + Alt + G: Đổi Movie Mode ⇄ Game Mode\n"
            f"• Ctrl + Alt + H: Ẩn / Hiện bóng nổi\n"
            f"• Ctrl + Alt + D: Tạm ngưng dịch\n"
            f"• Ctrl + Alt + T: Tiếp tục dịch\n"
            f"• Ctrl + Alt + Esc: Thoát hẳn"
        )

    def _current_screen_geometry(self, point: QPoint | None = None) -> QRect:
        screen = None
        if point is not None:
            screen = QApplication.screenAt(point)
        if screen is None:
            screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return QRect(0, 0, 1920, 1080)
        return screen.availableGeometry()

    def _place_initial_position(self) -> None:
        avail = self._current_screen_geometry()
        x = avail.right() - self.width() - 18
        y = avail.top() + int(avail.height() * 0.38)
        self.move(self._clamp_pos(QPoint(x, y), avail))

    def _clamp_pos(self, pos: QPoint, avail: QRect | None = None) -> QPoint:
        if avail is None:
            center = QPoint(pos.x() + self.width() // 2, pos.y() + self.height() // 2)
            avail = self._current_screen_geometry(center)
        min_x = avail.left()
        max_x = max(min_x, avail.right() - self.width() + 1)
        min_y = avail.top()
        max_y = max(min_y, avail.bottom() - self.height() + 1)
        return QPoint(
            max(min_x, min(max_x, pos.x())),
            max(min_y, min(max_y, pos.y())),
        )

    def _ball_center_global(self) -> QPoint:
        return QPoint(
            self.x() + self.width() // 2,
            self.y() + self.height() // 2,
        )

    def _is_right_side(self, avail: QRect) -> bool:
        return self._ball_center_global().x() >= avail.center().x()

    def _compute_satellite_targets(self) -> list[QPoint]:
        center = self._ball_center_global()
        avail = self._current_screen_geometry(center)
        fan_left = self._is_right_side(avail)

        # ~130 degree arc fanning toward open side of screen (top, middle, bottom)
        if fan_left:
            angles_deg = (245.0, 180.0, 115.0)
        else:
            angles_deg = (-65.0, 0.0, 65.0)

        targets: list[QPoint] = []
        half_sat = _SatelliteButton.CONTAINER_SIZE // 2
        for deg in angles_deg:
            rad = math.radians(deg)
            tx = int(round(center.x() + self.RADIAL_RADIUS * math.cos(rad) - half_sat))
            ty = int(round(center.y() + self.RADIAL_RADIUS * math.sin(rad) - half_sat))
            clamped_x = max(avail.left(), min(avail.right() - _SatelliteButton.CONTAINER_SIZE + 1, tx))
            clamped_y = max(avail.top(), min(avail.bottom() - _SatelliteButton.CONTAINER_SIZE + 1, ty))
            targets.append(QPoint(clamped_x, clamped_y))
        return targets

    def _satellite_origin(self) -> QPoint:
        center = self._ball_center_global()
        half_sat = _SatelliteButton.CONTAINER_SIZE // 2
        return QPoint(center.x() - half_sat, center.y() - half_sat)

    def _toggle_menu(self) -> None:
        if self._expanded:
            self.collapse_menu()
        else:
            self._expand_menu()

    def _expand_menu(self) -> None:
        self._expanded = True
        self._canvas.expanded = True
        self._canvas.update()
        self._update_main_tooltip()
        self._animate_satellites(expand=True)

    def _animate_satellites(self, expand: bool) -> None:
        if self._anim_group is not None:
            self._anim_group.stop()
            self._anim_group.deleteLater()
            self._anim_group = None

        origin = self._satellite_origin()
        targets = self._compute_satellite_targets()
        group = QParallelAnimationGroup(self)

        for sat, target in zip(self._satellites, targets):
            anim = QPropertyAnimation(sat, b"pos", group)
            if expand:
                sat.move(origin)
                sat.show()
                sat.raise_()
                anim.setDuration(220)
                anim.setStartValue(origin)
                anim.setEndValue(target)
                anim.setEasingCurve(QEasingCurve.Type.OutBack)
            else:
                anim.setDuration(175)
                anim.setStartValue(sat.pos())
                anim.setEndValue(origin)
                anim.setEasingCurve(QEasingCurve.Type.InBack)
            group.addAnimation(anim)

        if expand:
            self.raise_()
        else:
            group.finished.connect(self._hide_satellites_if_collapsed)

        self._anim_group = group
        group.start()

    def _hide_satellites_if_collapsed(self) -> None:
        if not self._expanded:
            for sat in self._satellites:
                sat.hide()

    def _on_busy_tick(self) -> None:
        self._canvas.busy_phase = (self._canvas.busy_phase + 0.16) % (2.0 * math.pi)
        self._canvas.update()

    def _on_lang_button_clicked(self) -> None:
        if self._lang_popup.isVisible():
            self._lang_popup.hide()
            return
        if (time.monotonic() - self._lang_popup.last_hidden_at) < 0.22:
            return
        self._lang_popup.set_state(
            self._current_lang,
            self._api_key_warning,
            self._text_color_mode,
            self._region_bg_style,
            self._app_mode,
        )
        self._lang_popup.adjustSize()

        sat_geo = self._btn_lang.geometry()
        avail = self._current_screen_geometry(sat_geo.center())
        popup_size: QSize = self._lang_popup.sizeHint()

        if self._is_right_side(avail):
            px = sat_geo.left() - popup_size.width() + 2
        else:
            px = sat_geo.right() - 2
        py = sat_geo.top() - 8

        px = max(avail.left(), min(avail.right() - popup_size.width() + 1, px))
        py = max(avail.top(), min(avail.bottom() - popup_size.height() + 1, py))
        self._lang_popup.move(px, py)
        self._lang_popup.show()
        self._lang_popup.raise_()

    def _on_popup_language_selected(self, lang: SourceLang) -> None:
        self.set_language(lang)
        self.language_changed.emit(lang)

    def _on_popup_text_color_selected(self, mode: str) -> None:
        self._text_color_mode = mode
        self.text_color_mode_changed.emit(mode)

    def _on_popup_region_bg_style_selected(self, style: str) -> None:
        self._region_bg_style = style
        self.region_bg_style_changed.emit(style)

    def _on_popup_app_mode_selected(self, mode: str) -> None:
        self._app_mode = mode
        self._update_main_tooltip()
        self.app_mode_changed.emit(mode)

    def _on_popup_settings_clicked(self) -> None:
        self.collapse_menu()
        self.settings_requested.emit()

    def _on_region_clicked(self) -> None:
        self.collapse_menu()
        self.region_mode_requested.emit()

    def _on_fullscreen_clicked(self) -> None:
        self.collapse_menu()
        self.fullscreen_mode_requested.emit()

    def _build_context_menu(self) -> _FrostedMenu:
        menu = _FrostedMenu(self)

        act_game_mode = QAction("🎮 Game Mode (HUD từng dòng • Ctrl + Alt + G)", menu)
        act_game_mode.setCheckable(True)
        act_game_mode.setChecked(self._app_mode == "game")
        act_game_mode.toggled.connect(self._on_context_game_mode_toggled)

        act_local = QAction("⚡ Nguồn AI: Ollama Local (Không giới hạn)", menu)
        act_local.setCheckable(True)
        act_local.setChecked(self._use_local_mode)
        act_local.toggled.connect(self._on_context_local_toggled)

        act_settings = QAction("⚙ Cài đặt AI & API Key", menu)
        act_hide_ball = QAction("Ẩn bóng nổi (Ctrl + Alt + H)", menu)
        act_pause = QAction("Tạm ngưng / Tiếp tục (Ctrl + Alt + D / T)", menu)
        act_exit = QAction("Thoát hẳn (Ctrl + Alt + Esc)", menu)

        act_settings.triggered.connect(lambda: (self.collapse_menu(), self.settings_requested.emit()))
        act_hide_ball.triggered.connect(self.hide_completely)
        act_pause.triggered.connect(self.pause_toggled.emit)
        act_exit.triggered.connect(self.exit_requested.emit)

        menu.addAction(act_game_mode)
        menu.addAction(act_local)
        menu.addSeparator()
        menu.addAction(act_settings)
        menu.addAction(act_hide_ball)
        menu.addAction(act_pause)
        menu.addSeparator()
        menu.addAction(act_exit)
        return menu

    def _on_context_game_mode_toggled(self, checked: bool) -> None:
        new_mode = "game" if checked else "movie"
        self.set_app_mode(new_mode)
        self.app_mode_changed.emit(new_mode)

    def _on_context_local_toggled(self, checked: bool) -> None:
        self._use_local_mode = bool(checked)
        self._update_main_tooltip()
        self.local_mode_toggled.emit(self._use_local_mode)

    def _show_context_menu(self, global_pos: QPoint) -> None:
        if self._lang_popup.isVisible():
            self._lang_popup.hide()

        menu = self._build_context_menu()
        menu.exec(global_pos)

    # ------------------------------------------------------------------
    # Qt Event overrides
    # ------------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        _apply_exclude_from_capture(int(self.winId()))

    def enterEvent(self, event) -> None:
        self._canvas.hovered = True
        self._canvas.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._canvas.hovered = False
        if not self._pressing:
            self._canvas.pressed = False
        self._canvas.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressing = True
            self._dragging = False
            self._press_global_pos = event.globalPosition().toPoint()
            self._press_window_pos = self.pos()
            self._canvas.pressed = True
            self._canvas.update()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pressing and (event.buttons() & Qt.MouseButton.LeftButton):
            curr_global = event.globalPosition().toPoint()
            delta = curr_global - self._press_global_pos
            dist = math.hypot(delta.x(), delta.y())
            if not self._dragging and dist > self.DRAG_THRESHOLD_PX:
                self._dragging = True
                if self._expanded:
                    self.collapse_menu()
            if self._dragging:
                new_pos = self._clamp_pos(self._press_window_pos + delta)
                self.move(new_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pressing:
            was_dragging = self._dragging
            self._pressing = False
            self._dragging = False
            self._canvas.pressed = False
            self._canvas.update()
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            if not was_dragging:
                self._toggle_menu()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def closeEvent(self, event) -> None:
        if self._busy_timer.isActive():
            self._busy_timer.stop()
        if self._anim_group is not None:
            self._anim_group.stop()
        self._lang_popup.hide()
        for sat in self._satellites:
            sat.hide()
        super().closeEvent(event)
