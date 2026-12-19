from __future__ import annotations

import threading
from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from models import (
    AppConfig,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    VALID_APP_MODES,
    VALID_PROVIDERS,
    VALID_STYLE_PRESETS,
    parse_delimited_items,
)

_APP_MODE_ITEMS: list[tuple[str, str]] = [
    ("🎬 Movie Mode — Xem phim / Phụ đề (Mặc định)", "movie"),
    ("🎮 Game Mode — Chơi game HUD từng dòng", "game"),
]

_PROVIDER_ITEMS: list[tuple[str, str]] = [
    ("Gemini AI (Khuyên dùng - Free tier)", "gemini"),
    ("OpenAI Compatible (Groq / DeepSeek / Ollama)", "openai_compat"),
    ("Miễn phí mặc định (Google Translate)", "free_fallback"),
]

_STYLE_PRESET_ITEMS: list[tuple[str, str]] = [
    ("Tự nhiên & Hán-Việt chuẩn", "natural"),
    ("Văn học / Cổ trang giàu Hán-Việt", "han_viet_literary"),
    ("Gọn nhẹ UI / Game", "game_ui"),
]

_MODEL_SUGGESTIONS: dict[str, list[str]] = {
    "gemini": [
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ],
    "openai_compat": [
        "llama-3.3-70b-versatile, qwen/qwen3-32b",
        "llama-3.3-70b-versatile",
        "qwen/qwen3-32b",
        "deepseek-chat",
        "qwen2.5:3b",
    ],
    "free_fallback": [],
}

_OLLAMA_MODEL_SUGGESTIONS: list[str] = [
    "qwen2.5:3b",
    "qwen2.5:7b",
    "qwen3:4b",
    "gemma3:4b",
]

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODELS = "llama-3.3-70b-versatile, qwen/qwen3-32b"
GEMINI_DEFAULT_MODELS = "gemini-3.5-flash-lite"


def _mask_keys_preview(raw: str) -> str:
    keys = parse_delimited_items(raw)
    masked_lines: list[str] = []
    for k in keys:
        if len(k) <= 8:
            masked_lines.append("•" * max(4, len(k)))
        else:
            masked_lines.append(f"{k[:4]}{'•' * 10}{k[-4:]}")
    return "\n".join(masked_lines)


class SettingsDialog(QDialog):
    """Clean modern light-mode settings dialog for LumenTrans with Multi-Key Pool & Local Ollama mode."""

    config_saved = pyqtSignal(object)  # AppConfig
    _test_finished = pyqtSignal(bool, str)

    def __init__(
        self,
        config: AppConfig,
        test_callback: Callable[[AppConfig], tuple[bool, str]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._original_config = AppConfig.from_dict(config.to_dict())
        self._test_callback = test_callback
        self._testing = False
        self._is_closing = False
        self._keys_masked = False
        self._raw_api_keys: str = self._original_config.api_key
        self._last_models: dict[str, str] = {
            "gemini": GEMINI_DEFAULT_MODELS,
            "openai_compat": GROQ_DEFAULT_MODELS,
        }
        if self._original_config.provider in self._last_models and self._original_config.model_name:
            self._last_models[self._original_config.provider] = self._original_config.model_name
        self._active_provider = self._original_config.provider

        self.setWindowTitle("Cài đặt LumenTrans")
        self.setMinimumWidth(560)
        self.setModal(True)
        self._apply_stylesheet()
        self._build_ui()
        self._populate_from_config(self._original_config)
        self._test_finished.connect(self._on_test_finished, Qt.ConnectionType.QueuedConnection)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(
            """
            QDialog {
                background-color: #f8fafc;
                color: #0f172a;
                font-family: "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QFrame#sectionCard {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
            }
            QFrame#localCard {
                background-color: #f0fdf4;
                border: 1px solid #bbf7d0;
                border-radius: 12px;
            }
            QFrame#amberBanner {
                background-color: #fffbeb;
                border: 1px solid #fcd34d;
                border-radius: 10px;
            }
            QLabel#sectionTitle {
                color: #0f172a;
                font-size: 13px;
                font-weight: 700;
                background: transparent;
            }
            QLabel#fieldLabel {
                color: #334155;
                font-size: 12.5px;
                font-weight: 500;
                background: transparent;
            }
            QLabel#mutedHint {
                color: #64748b;
                font-size: 11.5px;
                background: transparent;
            }
            QLabel#keyCountBadge {
                color: #0369a1;
                background-color: #e0f2fe;
                border: 1px solid #bae6fd;
                border-radius: 8px;
                padding: 2px 8px;
                font-size: 11.5px;
                font-weight: 600;
            }
            QLineEdit, QPlainTextEdit, QComboBox, QSpinBox {
                background-color: #ffffff;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                padding: 6px 10px;
                selection-background-color: #bae6fd;
                selection-color: #0f172a;
            }
            QLineEdit, QComboBox, QSpinBox {
                min-height: 20px;
            }
            QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {
                border: 1.5px solid #0ea5e9;
            }
            QLineEdit:disabled, QPlainTextEdit:disabled, QComboBox:disabled, QSpinBox:disabled {
                background-color: #f1f5f9;
                color: #94a3b8;
            }
            QComboBox::drop-down {
                border: none;
                width: 24px;
            }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                selection-background-color: #e0f2fe;
                selection-color: #0f172a;
                padding: 4px;
            }
            QCheckBox {
                color: #0f172a;
                font-weight: 600;
                spacing: 8px;
                background: transparent;
            }
            QPushButton#presetBtn {
                background-color: #f8fafc;
                color: #1e293b;
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                padding: 5px 10px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#presetBtn:hover {
                background-color: #e0f2fe;
                border-color: #38bdf8;
                color: #0369a1;
            }
            QPushButton#presetBtnActive {
                background-color: #e0f2fe;
                color: #0369a1;
                border: 1.5px solid #0ea5e9;
                border-radius: 8px;
                padding: 5px 10px;
                font-size: 12px;
                font-weight: 700;
            }
            QPushButton#secondaryBtn {
                background-color: #ffffff;
                color: #1e293b;
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                padding: 6px 12px;
                font-weight: 500;
            }
            QPushButton#secondaryBtn:hover {
                background-color: #f1f5f9;
                border-color: #94a3b8;
            }
            QPushButton#secondaryBtn:disabled {
                background-color: #f8fafc;
                color: #94a3b8;
                border-color: #e2e8f0;
            }
            QPushButton#primaryBtn {
                background-color: #0ea5e9;
                color: #ffffff;
                border: none;
                border-radius: 8px;
                padding: 8px 18px;
                font-weight: 600;
            }
            QPushButton#primaryBtn:hover {
                background-color: #0284c7;
            }
            QPushButton#primaryBtn:pressed {
                background-color: #0369a1;
            }
            QSlider::groove:horizontal {
                border: none;
                height: 6px;
                background: #e2e8f0;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #0ea5e9;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #ffffff;
                border: 2px solid #0ea5e9;
                width: 16px;
                height: 16px;
                margin: -6px 0;
                border-radius: 9px;
            }
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        # Header
        header_title = QLabel("Cài đặt LumenTrans", self)
        header_title.setStyleSheet(
            "font-size: 17px; font-weight: 700; color: #0f172a; background: transparent;"
        )
        header_sub = QLabel(
            "Chọn Nguồn AI (Cloud AI xoay vòng nhiều key hoặc Ollama Local không giới hạn) và Chế độ hiển thị (Movie / Game Mode).",
            self,
        )
        header_sub.setObjectName("mutedHint")
        root.addWidget(header_title)
        root.addWidget(header_sub)

        # Friendly soft-amber banner when no API key is configured and local mode is off
        self._amber_banner = QFrame(self)
        self._amber_banner.setObjectName("amberBanner")
        banner_layout = QHBoxLayout(self._amber_banner)
        banner_layout.setContentsMargins(12, 8, 12, 8)
        banner_layout.setSpacing(10)

        banner_icon = QLabel("✨", self._amber_banner)
        banner_icon.setStyleSheet("font-size: 15px; background: transparent;")
        banner_icon.setAlignment(Qt.AlignmentFlag.AlignTop)
        banner_layout.addWidget(banner_icon)

        banner_text = QLabel(
            "<b>Chưa cấu hình API Key AI.</b> Dán 1 hoặc nhiều <b>Gemini / Groq API Key</b> "
            "(mỗi dòng 1 key để tự xoay vòng chống hết quota) hoặc bật <b>Ollama Local</b> bên dưới.",
            self._amber_banner,
        )
        banner_text.setWordWrap(True)
        banner_text.setStyleSheet("color: #92400e; font-size: 12px; background: transparent;")
        banner_layout.addWidget(banner_text, 1)
        root.addWidget(self._amber_banner)

        # Section 1: Cloud AI Provider & Multi-Key Pool
        ai_card = QFrame(self)
        ai_card.setObjectName("sectionCard")
        ai_card_layout = QVBoxLayout(ai_card)
        ai_card_layout.setContentsMargins(15, 12, 15, 12)
        ai_card_layout.setSpacing(9)

        ai_title_row = QHBoxLayout()
        ai_title_row.setContentsMargins(0, 0, 0, 0)
        ai_title = QLabel("Nguồn AI: Cloud AI & Chọn nhanh Preset", ai_card)
        ai_title.setObjectName("sectionTitle")
        ai_title_row.addWidget(ai_title)
        ai_title_row.addStretch(1)

        self._key_count_badge = QLabel("0 key", ai_card)
        self._key_count_badge.setObjectName("keyCountBadge")
        ai_title_row.addWidget(self._key_count_badge)
        ai_card_layout.addLayout(ai_title_row)

        # Quick Preset buttons: Gemini AI | Groq Free | Ollama Local
        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(8)

        self._preset_gemini_btn = QPushButton("Gemini AI", ai_card)
        self._preset_gemini_btn.setObjectName("presetBtn")
        self._preset_gemini_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._preset_gemini_btn.clicked.connect(self._apply_preset_gemini)
        preset_row.addWidget(self._preset_gemini_btn)

        self._preset_groq_btn = QPushButton("Groq Free (llama-3.3-70b / qwen3-32b)", ai_card)
        self._preset_groq_btn.setObjectName("presetBtn")
        self._preset_groq_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._preset_groq_btn.clicked.connect(self._apply_preset_groq)
        preset_row.addWidget(self._preset_groq_btn)

        self._preset_ollama_btn = QPushButton("Ollama Local", ai_card)
        self._preset_ollama_btn.setObjectName("presetBtn")
        self._preset_ollama_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._preset_ollama_btn.clicked.connect(self._apply_preset_ollama)
        preset_row.addWidget(self._preset_ollama_btn)

        ai_card_layout.addLayout(preset_row)

        ai_form = QFormLayout()
        ai_form.setContentsMargins(0, 2, 0, 0)
        ai_form.setHorizontalSpacing(12)
        ai_form.setVerticalSpacing(8)
        ai_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

        # Provider dropdown
        self._provider_combo = QComboBox(ai_card)
        for label, value in _PROVIDER_ITEMS:
            if value in VALID_PROVIDERS:
                self._provider_combo.addItem(label, value)
        self._provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        ai_form.addRow(self._make_label("Nhà cung cấp:", ai_card), self._provider_combo)

        # Multi-line API Key Pool + Mask toggle
        self._api_key_label = self._make_label("API Key Pool:", ai_card)
        self._api_key_container = QWidget(ai_card)
        key_row = QHBoxLayout(self._api_key_container)
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.setSpacing(6)

        self._api_key_edit = QPlainTextEdit(self._api_key_container)
        self._api_key_edit.setFixedHeight(64)
        self._api_key_edit.setPlaceholderText(
            "Dán 1 hoặc nhiều API Key (mỗi dòng 1 key hoặc cách nhau bằng dấu phẩy)"
        )
        self._api_key_edit.textChanged.connect(self._on_api_key_text_changed)
        key_row.addWidget(self._api_key_edit, 1)

        self._toggle_key_btn = QPushButton("Che key", self._api_key_container)
        self._toggle_key_btn.setObjectName("secondaryBtn")
        self._toggle_key_btn.setCheckable(True)
        self._toggle_key_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_key_btn.setFixedWidth(74)
        self._toggle_key_btn.toggled.connect(self._on_toggle_key_visibility)
        key_row.addWidget(self._toggle_key_btn, 0, Qt.AlignmentFlag.AlignTop)
        ai_form.addRow(self._api_key_label, self._api_key_container)

        # Base URL row (shown/enabled for openai_compat)
        self._base_url_label = self._make_label("Base URL:", ai_card)
        self._base_url_edit = QLineEdit(ai_card)
        self._base_url_edit.setPlaceholderText("https://api.groq.com/openai/v1")
        self._base_url_edit.textChanged.connect(self._update_amber_banner)
        ai_form.addRow(self._base_url_label, self._base_url_edit)

        # Model editable combo box (supports comma-separated model rotation)
        self._model_label = self._make_label("Mô hình (Model):", ai_card)
        self._model_combo = QComboBox(ai_card)
        self._model_combo.setEditable(True)
        self._model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._model_combo.setToolTip(
            "Có thể nhập nhiều model cách nhau bằng dấu phẩy để tự động xoay vòng khi gặp HTTP 429."
        )
        ai_form.addRow(self._model_label, self._model_combo)

        ai_card_layout.addLayout(ai_form)

        # Connection test row
        test_row = QHBoxLayout()
        test_row.setContentsMargins(0, 2, 0, 0)
        test_row.setSpacing(10)

        self._test_btn = QPushButton("Kiểm tra kết nối", ai_card)
        self._test_btn.setObjectName("secondaryBtn")
        self._test_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._test_btn.clicked.connect(self._on_test_clicked)
        test_row.addWidget(self._test_btn)

        self._test_status_label = QLabel("", ai_card)
        self._test_status_label.setWordWrap(True)
        self._test_status_label.setStyleSheet("font-size: 12px; color: #64748b; background: transparent;")
        test_row.addWidget(self._test_status_label, 1)
        ai_card_layout.addLayout(test_row)

        root.addWidget(ai_card)

        # Section 2: Local Ollama Mode (Movie Mode - Unlimited)
        local_card = QFrame(self)
        local_card.setObjectName("localCard")
        local_layout = QVBoxLayout(local_card)
        local_layout.setContentsMargins(15, 11, 15, 11)
        local_layout.setSpacing(8)

        self._local_mode_checkbox = QCheckBox(
            "⚡ Dùng Nguồn AI: Ollama Local (Không giới hạn, không nhịp chờ — dùng được cho cả Movie & Game Mode)",
            local_card,
        )
        self._local_mode_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self._local_mode_checkbox.toggled.connect(self._on_local_mode_toggled)
        local_layout.addWidget(self._local_mode_checkbox)

        local_form = QFormLayout()
        local_form.setContentsMargins(0, 2, 0, 0)
        local_form.setHorizontalSpacing(12)
        local_form.setVerticalSpacing(7)
        local_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._ollama_url_edit = QLineEdit(local_card)
        self._ollama_url_edit.setPlaceholderText(DEFAULT_OLLAMA_URL)
        local_form.addRow(self._make_label("Ollama URL:", local_card), self._ollama_url_edit)

        self._ollama_model_combo = QComboBox(local_card)
        self._ollama_model_combo.setEditable(True)
        self._ollama_model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for m in _OLLAMA_MODEL_SUGGESTIONS:
            self._ollama_model_combo.addItem(m)
        local_form.addRow(self._make_label("Ollama Model:", local_card), self._ollama_model_combo)

        local_layout.addLayout(local_form)
        root.addWidget(local_card)

        # Section 3: Style & Overlay Display
        pref_card = QFrame(self)
        pref_card.setObjectName("sectionCard")
        pref_card_layout = QVBoxLayout(pref_card)
        pref_card_layout.setContentsMargins(15, 11, 15, 11)
        pref_card_layout.setSpacing(8)

        pref_title = QLabel("Phong cách dịch & Hiển thị Overlay", pref_card)
        pref_title.setObjectName("sectionTitle")
        pref_card_layout.addWidget(pref_title)

        pref_form = QFormLayout()
        pref_form.setContentsMargins(0, 2, 0, 0)
        pref_form.setHorizontalSpacing(12)
        pref_form.setVerticalSpacing(8)
        pref_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        # App Mode selector (Movie Mode vs Game Mode)
        self._app_mode_combo = QComboBox(pref_card)
        for label, value in _APP_MODE_ITEMS:
            if value in VALID_APP_MODES:
                self._app_mode_combo.addItem(label, value)
        self._app_mode_combo.setToolTip(
            "Movie Mode giữ nguyên luồng dịch phụ đề phim. Game Mode tách từng dòng HUD, bảo vệ nút bấm và chống nháy (Ctrl + Alt + G)."
        )
        pref_form.addRow(self._make_label("Chế độ hoạt động:", pref_card), self._app_mode_combo)

        # Style preset dropdown
        self._style_combo = QComboBox(pref_card)
        for label, value in _STYLE_PRESET_ITEMS:
            if value in VALID_STYLE_PRESETS:
                self._style_combo.addItem(label, value)
        pref_form.addRow(self._make_label("Phong cách dịch:", pref_card), self._style_combo)

        # Scan interval spinbox (200 - 2000 ms)
        self._interval_spin = QSpinBox(pref_card)
        self._interval_spin.setRange(200, 2000)
        self._interval_spin.setSingleStep(50)
        self._interval_spin.setSuffix(" ms")
        self._interval_spin.setToolTip("Khoảng thời gian giữa các lần kiểm tra thay đổi màn hình (mặc định 450 ms)")
        pref_form.addRow(self._make_label("Chu kỳ quét:", pref_card), self._interval_spin)

        # Overlay opacity slider (180 - 255)
        opacity_container = QWidget(pref_card)
        opacity_row = QHBoxLayout(opacity_container)
        opacity_row.setContentsMargins(0, 0, 0, 0)
        opacity_row.setSpacing(10)

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal, opacity_container)
        self._opacity_slider.setRange(180, 255)
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        opacity_row.addWidget(self._opacity_slider, 1)

        self._opacity_value_label = QLabel("245 (96%)", opacity_container)
        self._opacity_value_label.setFixedWidth(74)
        self._opacity_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._opacity_value_label.setStyleSheet("color: #334155; font-weight: 600; background: transparent;")
        opacity_row.addWidget(self._opacity_value_label)

        pref_form.addRow(self._make_label("Độ mờ Overlay:", pref_card), opacity_container)
        pref_card_layout.addLayout(pref_form)

        hotkey_hint = QLabel(
            "Phím tắt:  <b>Ctrl + Alt + G</b> Đổi Movie ⇄ Game Mode  •  "
            "<b>Ctrl + Alt + H</b> Ẩn/Hiện bóng nổi  •  "
            "<b>Ctrl + Alt + D</b> Tạm ngưng  •  "
            "<b>Ctrl + Alt + T</b> Tiếp tục  •  "
            "<b>Ctrl + Alt + Esc</b> Thoát hẳn",
            pref_card,
        )
        hotkey_hint.setWordWrap(True)
        hotkey_hint.setObjectName("mutedHint")
        pref_card_layout.addWidget(hotkey_hint)
        root.addWidget(pref_card)

        # Footer buttons
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        footer.setSpacing(10)
        footer.addStretch(1)

        self._cancel_btn = QPushButton("Hủy", self)
        self._cancel_btn.setObjectName("secondaryBtn")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self._cancel_btn)

        self._save_btn = QPushButton("Lưu cài đặt", self)
        self._save_btn.setObjectName("primaryBtn")
        self._save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._save_btn.setDefault(True)
        self._save_btn.clicked.connect(self._on_save_clicked)
        footer.addWidget(self._save_btn)

        root.addLayout(footer)

    @staticmethod
    def _make_label(text: str, parent: QWidget) -> QLabel:
        lbl = QLabel(text, parent)
        lbl.setObjectName("fieldLabel")
        return lbl

    # ------------------------------------------------------------------
    # Quick Presets
    # ------------------------------------------------------------------

    def _apply_preset_gemini(self) -> None:
        self._local_mode_checkbox.setChecked(False)
        idx = self._provider_combo.findData("gemini")
        if idx >= 0:
            self._provider_combo.setCurrentIndex(idx)
        self._populate_models_for_provider("gemini", preferred_model=GEMINI_DEFAULT_MODELS)
        self._refresh_preset_styles()
        self._update_amber_banner()
        self._test_status_label.setText("Đã chọn nhanh Gemini AI — có thể dán nhiều key để xoay vòng.")

    def _apply_preset_groq(self) -> None:
        self._local_mode_checkbox.setChecked(False)
        idx = self._provider_combo.findData("openai_compat")
        if idx >= 0:
            self._provider_combo.setCurrentIndex(idx)
        self._base_url_edit.setText(GROQ_BASE_URL)
        self._populate_models_for_provider("openai_compat", preferred_model=GROQ_DEFAULT_MODELS)
        self._refresh_preset_styles()
        self._update_amber_banner()
        self._test_status_label.setText(
            "Đã chọn nhanh Groq Free (llama-3.3-70b / qwen3-32b) — dán Groq API Key (gsk_...) vào ô trên."
        )

    def _apply_preset_ollama(self) -> None:
        self._local_mode_checkbox.setChecked(True)
        if not self._ollama_url_edit.text().strip():
            self._ollama_url_edit.setText(DEFAULT_OLLAMA_URL)
        if not self._ollama_model_combo.currentText().strip():
            self._ollama_model_combo.setEditText(DEFAULT_OLLAMA_MODEL)
        self._refresh_preset_styles()
        self._update_amber_banner()
        self._test_status_label.setText(
            f"Đã chọn nguồn AI Ollama Local ({self._ollama_model_combo.currentText().strip()}) — không giới hạn quota."
        )

    def _refresh_preset_styles(self) -> None:
        is_local = self._local_mode_checkbox.isChecked()
        provider = self._current_provider()
        is_groq = (not is_local) and provider == "openai_compat" and "groq.com" in self._base_url_edit.text().lower()
        is_gemini = (not is_local) and provider == "gemini"

        for btn, active in (
            (self._preset_gemini_btn, is_gemini),
            (self._preset_groq_btn, is_groq),
            (self._preset_ollama_btn, is_local),
        ):
            btn.setObjectName("presetBtnActive" if active else "presetBtn")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    # ------------------------------------------------------------------
    # State Sync & Config Building
    # ------------------------------------------------------------------

    def _populate_from_config(self, cfg: AppConfig) -> None:
        provider_idx = self._provider_combo.findData(cfg.provider)
        if provider_idx < 0:
            provider_idx = 0
        self._provider_combo.blockSignals(True)
        self._provider_combo.setCurrentIndex(provider_idx)
        self._provider_combo.blockSignals(False)

        self._active_provider = self._current_provider()
        self._raw_api_keys = cfg.api_key
        self._keys_masked = False
        self._toggle_key_btn.blockSignals(True)
        self._toggle_key_btn.setChecked(False)
        self._toggle_key_btn.setText("Che key")
        self._toggle_key_btn.blockSignals(False)

        self._api_key_edit.blockSignals(True)
        self._api_key_edit.setReadOnly(False)
        self._api_key_edit.setPlainText(cfg.api_key)
        self._api_key_edit.blockSignals(False)

        self._base_url_edit.setText(cfg.api_base_url or "https://api.openai.com/v1")
        self._populate_models_for_provider(self._active_provider, preferred_model=cfg.model_name)

        # Local Ollama fields
        self._local_mode_checkbox.blockSignals(True)
        self._local_mode_checkbox.setChecked(bool(cfg.use_local_mode))
        self._local_mode_checkbox.blockSignals(False)
        self._ollama_url_edit.setText(cfg.local_ollama_url or DEFAULT_OLLAMA_URL)
        ollama_model = cfg.local_ollama_model or DEFAULT_OLLAMA_MODEL
        om_idx = self._ollama_model_combo.findText(ollama_model)
        if om_idx >= 0:
            self._ollama_model_combo.setCurrentIndex(om_idx)
        else:
            self._ollama_model_combo.setEditText(ollama_model)

        mode_idx = self._app_mode_combo.findData(cfg.app_mode)
        if mode_idx >= 0:
            self._app_mode_combo.setCurrentIndex(mode_idx)

        style_idx = self._style_combo.findData(cfg.style_preset)
        if style_idx >= 0:
            self._style_combo.setCurrentIndex(style_idx)

        self._interval_spin.setValue(max(200, min(2000, int(cfg.scan_interval_ms))))
        opacity_val = max(180, min(255, int(cfg.overlay_opacity)))
        self._opacity_slider.setValue(opacity_val)
        self._on_opacity_changed(opacity_val)

        self._sync_provider_fields()
        self._update_key_count_badge()
        self._refresh_preset_styles()
        self._update_amber_banner()

    def _current_provider(self) -> str:
        val = self._provider_combo.currentData()
        return str(val) if val in VALID_PROVIDERS else "gemini"

    def _populate_models_for_provider(self, provider: str, preferred_model: str | None = None) -> None:
        suggestions = _MODEL_SUGGESTIONS.get(provider, [])
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        for model in suggestions:
            self._model_combo.addItem(model)

        target_model = (preferred_model or "").strip()
        if not target_model:
            target_model = self._last_models.get(provider, suggestions[0] if suggestions else "")

        if target_model:
            idx = self._model_combo.findText(target_model)
            if idx >= 0:
                self._model_combo.setCurrentIndex(idx)
            else:
                self._model_combo.setEditText(target_model)
        self._model_combo.blockSignals(False)

    def _sync_provider_fields(self) -> None:
        provider = self._current_provider()
        is_fallback = provider == "free_fallback"
        is_openai = provider == "openai_compat"

        self._api_key_label.setVisible(not is_fallback)
        self._api_key_container.setVisible(not is_fallback)
        self._api_key_edit.setEnabled(not is_fallback)
        self._toggle_key_btn.setEnabled(not is_fallback)

        self._base_url_label.setVisible(is_openai)
        self._base_url_edit.setVisible(is_openai)
        self._base_url_edit.setEnabled(is_openai)

        self._model_label.setVisible(not is_fallback)
        self._model_combo.setVisible(not is_fallback)
        self._model_combo.setEnabled(not is_fallback)

        if provider == "gemini":
            self._api_key_edit.setPlaceholderText(
                "Dán 1 hoặc nhiều Gemini API Key (mỗi dòng 1 key hoặc cách nhau dấu phẩy)"
            )
        elif is_openai:
            self._api_key_edit.setPlaceholderText(
                "Dán 1 hoặc nhiều Groq / DeepSeek / OpenAI API Key (mỗi dòng 1 key)"
            )

        self.adjustSize()

    def _update_key_count_badge(self) -> None:
        keys = parse_delimited_items(self._raw_api_keys)
        count = len(keys)
        if count > 1:
            self._key_count_badge.setText(f"{count} key • tự xoay vòng")
        elif count == 1:
            self._key_count_badge.setText("1 key")
        else:
            self._key_count_badge.setText("0 key")

    def _update_amber_banner(self) -> None:
        cfg = self.build_config()
        show_banner = cfg.needs_api_key_notice()
        self._amber_banner.setVisible(show_banner)
        self._refresh_preset_styles()

    def build_config(self) -> AppConfig:
        provider = self._current_provider()
        style = str(self._style_combo.currentData() or "natural")
        model_text = self._model_combo.currentText().strip()
        if not model_text:
            suggestions = _MODEL_SUGGESTIONS.get(provider, [])
            model_text = suggestions[0] if suggestions else self._original_config.model_name

        base_url = self._base_url_edit.text().strip() or "https://api.openai.com/v1"
        raw_keys = self._raw_api_keys if self._keys_masked else self._api_key_edit.toPlainText().strip()
        ollama_url = self._ollama_url_edit.text().strip() or DEFAULT_OLLAMA_URL
        ollama_model = self._ollama_model_combo.currentText().strip() or DEFAULT_OLLAMA_MODEL

        app_mode = str(self._app_mode_combo.currentData() or "movie")

        return AppConfig(
            source_lang=self._original_config.source_lang,
            provider=provider,
            api_key=raw_keys,
            api_base_url=base_url,
            model_name=model_text,
            style_preset=style,
            scan_interval_ms=int(self._interval_spin.value()),
            diff_threshold=self._original_config.diff_threshold,
            overlay_opacity=int(self._opacity_slider.value()),
            local_ollama_url=ollama_url,
            local_ollama_model=ollama_model,
            use_local_mode=bool(self._local_mode_checkbox.isChecked()),
            text_color_mode=self._original_config.text_color_mode,
            region_bg_style=self._original_config.region_bg_style,
            app_mode=app_mode,
        )

    # ------------------------------------------------------------------
    # Slots & Events
    # ------------------------------------------------------------------

    def _on_api_key_text_changed(self) -> None:
        if not self._keys_masked:
            self._raw_api_keys = self._api_key_edit.toPlainText().strip()
        self._update_key_count_badge()
        self._update_amber_banner()

    def _on_local_mode_toggled(self, _checked: bool) -> None:
        self._refresh_preset_styles()
        self._update_amber_banner()
        self._test_status_label.setText("")

    def _on_provider_changed(self, _index: int) -> None:
        prev_provider = self._active_provider
        if prev_provider in self._last_models:
            prev_model = self._model_combo.currentText().strip()
            if prev_model:
                self._last_models[prev_provider] = prev_model

        new_provider = self._current_provider()
        self._active_provider = new_provider
        self._populate_models_for_provider(new_provider)
        self._sync_provider_fields()
        self._refresh_preset_styles()
        self._update_amber_banner()
        self._test_status_label.setText("")

    def _on_toggle_key_visibility(self, checked: bool) -> None:
        self._api_key_edit.blockSignals(True)
        if checked:
            self._raw_api_keys = self._api_key_edit.toPlainText().strip()
            self._keys_masked = True
            self._api_key_edit.setReadOnly(True)
            self._api_key_edit.setPlainText(_mask_keys_preview(self._raw_api_keys))
            self._toggle_key_btn.setText("Hiện key")
        else:
            self._keys_masked = False
            self._api_key_edit.setReadOnly(False)
            self._api_key_edit.setPlainText(self._raw_api_keys)
            self._toggle_key_btn.setText("Che key")
        self._api_key_edit.blockSignals(False)

    def _on_opacity_changed(self, value: int) -> None:
        pct = int(round((value / 255.0) * 100))
        self._opacity_value_label.setText(f"{value} ({pct}%)")

    def _on_test_clicked(self) -> None:
        if self._testing:
            return
        if self._test_callback is None:
            self._set_status_message(False, "Chức năng kiểm tra kết nối chưa được kết nối.")
            return

        cfg = self.build_config()
        self._testing = True
        self._test_btn.setEnabled(False)
        self._test_btn.setText("Đang kiểm tra...")
        self._test_status_label.setStyleSheet("font-size: 12px; color: #0284c7; background: transparent;")
        self._test_status_label.setText("Đang gửi yêu cầu kiểm tra kết nối...")

        callback = self._test_callback

        def _worker() -> None:
            try:
                ok, msg = callback(cfg)
            except Exception as exc:
                ok, msg = False, f"Lỗi kiểm tra: {exc}"
            if not self._is_closing:
                try:
                    self._test_finished.emit(bool(ok), str(msg or ""))
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="settings-conn-test", daemon=True).start()

    @pyqtSlot(bool, str)
    def _on_test_finished(self, ok: bool, message: str) -> None:
        self._testing = False
        self._test_btn.setEnabled(True)
        self._test_btn.setText("Kiểm tra kết nối")
        self._set_status_message(ok, message)

    def _set_status_message(self, ok: bool, message: str) -> None:
        if ok:
            self._test_status_label.setStyleSheet(
                "font-size: 12px; font-weight: 500; color: #047857; background: transparent;"
            )
            prefix = "✓ "
        else:
            self._test_status_label.setStyleSheet(
                "font-size: 12px; font-weight: 500; color: #b91c1c; background: transparent;"
            )
            prefix = "✕ "
        self._test_status_label.setText(f"{prefix}{message}")

    def _on_save_clicked(self) -> None:
        new_config = self.build_config()
        self.config_saved.emit(new_config)
        self.accept()

    def closeEvent(self, event) -> None:
        self._is_closing = True
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._is_closing = True
        super().done(result)
