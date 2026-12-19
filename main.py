from __future__ import annotations

import logging
import signal
import sys

from PyQt6.QtCore import QObject, QRect, Qt, QTimer, pyqtSlot
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication

from config_manager import ConfigManager
from floating_ball import FloatingBall
from hotkey_manager import HotkeyManager
from models import AppConfig, SourceLang, TranslateMode, VALID_APP_MODES
from overlay_canvas import OverlayCanvas
from pipeline import TranslationPipeline
from region_selector import RegionSelector
from settings_dialog import SettingsDialog
from strategies.game_mode import GameOverlayCanvas, GameTranslationPipeline

logger = logging.getLogger("lumentrans")


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )


def _primary_screen_metrics() -> tuple[float, tuple[int, int]]:
    """Return (devicePixelRatio, (origin_x_logical, origin_y_logical)) for primary screen."""
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return (1.0, (0, 0))
    dpr = float(screen.devicePixelRatio())
    if dpr <= 0:
        dpr = 1.0
    origin = screen.geometry().topLeft()
    return (dpr, (origin.x(), origin.y()))


class LumenTransApp(QObject):
    """Main application coordinator connecting UI, Overlay, Hotkeys, and TranslationPipeline."""

    def __init__(self, config_manager: ConfigManager | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._shutting_down: bool = False
        self._was_active_before_select: bool = False
        self._active_region_rect: QRect | None = None
        self._settings_dialog: SettingsDialog | None = None

        self.config_manager: ConfigManager = config_manager if config_manager is not None else ConfigManager()
        self.config: AppConfig = self.config_manager.load()

        # Core components — Movie Mode (default, 100% preserved)
        self.overlay = OverlayCanvas()
        self.overlay.set_opacity(self.config.overlay_opacity)
        self.overlay.set_text_color_mode(self.config.text_color_mode)
        self.overlay.set_region_bg_style(self.config.region_bg_style)

        # Core components — Game Mode (completely isolated pipeline & HUD overlay)
        self.game_overlay = GameOverlayCanvas()
        self.game_overlay.set_opacity(self.config.overlay_opacity)
        self.game_overlay.set_text_color_mode(self.config.text_color_mode)

        self.floating_ball = FloatingBall(initial_lang=self.config.source_lang)
        self.floating_ball.set_language(self.config.source_lang)
        self.floating_ball.set_text_color_mode(self.config.text_color_mode)
        self.floating_ball.set_region_bg_style(self.config.region_bg_style)
        self.floating_ball.set_app_mode(self.config.app_mode)
        self.floating_ball.set_api_key_warning(self.config.needs_api_key_notice())
        self.floating_ball.set_local_mode(self.config.use_local_mode)
        self.floating_ball.set_status("idle")

        self.region_selector = RegionSelector()
        self.pipeline = TranslationPipeline(self.config)
        self.game_pipeline = GameTranslationPipeline(
            self.config,
            ocr_engine=self.pipeline._ocr,
        )
        self.hotkey_manager = HotkeyManager()

        initial_stats = self._active_pipeline().get_runtime_stats()
        self.floating_ball.set_runtime_info(
            str(initial_stats.get("source_label", "")),
            int(initial_stats.get("requests_today", 0)),
        )

        self._wire_signals()

    def _is_game_mode(self) -> bool:
        return self.config.app_mode == "game"

    def _active_pipeline(self) -> TranslationPipeline | GameTranslationPipeline:
        return self.game_pipeline if self._is_game_mode() else self.pipeline

    def _active_overlay(self) -> OverlayCanvas | GameOverlayCanvas:
        return self.game_overlay if self._is_game_mode() else self.overlay

    def _wire_signals(self) -> None:
        # Movie Mode Pipeline -> Overlay / FloatingBall (cross-thread QueuedConnection)
        self.pipeline.blocks_ready.connect(
            self._on_blocks_ready,
            Qt.ConnectionType.QueuedConnection,
        )
        self.pipeline.clear_requested.connect(
            self._on_clear_requested,
            Qt.ConnectionType.QueuedConnection,
        )
        self.pipeline.status_changed.connect(
            self._on_movie_status_changed,
            Qt.ConnectionType.QueuedConnection,
        )
        self.pipeline.error_occurred.connect(
            self._on_pipeline_error,
            Qt.ConnectionType.QueuedConnection,
        )
        self.pipeline.stats_updated.connect(
            self.floating_ball.set_runtime_info,
            Qt.ConnectionType.QueuedConnection,
        )

        # Game Mode Pipeline -> GameOverlay / FloatingBall (cross-thread QueuedConnection)
        self.game_pipeline.blocks_ready.connect(
            self._on_game_blocks_ready,
            Qt.ConnectionType.QueuedConnection,
        )
        self.game_pipeline.clear_requested.connect(
            self._on_game_clear_requested,
            Qt.ConnectionType.QueuedConnection,
        )
        self.game_pipeline.status_changed.connect(
            self._on_game_status_changed,
            Qt.ConnectionType.QueuedConnection,
        )
        self.game_pipeline.error_occurred.connect(
            self._on_pipeline_error,
            Qt.ConnectionType.QueuedConnection,
        )
        self.game_pipeline.stats_updated.connect(
            self.floating_ball.set_runtime_info,
            Qt.ConnectionType.QueuedConnection,
        )

        # FloatingBall actions
        self.floating_ball.language_changed.connect(self._on_language_changed)
        self.floating_ball.text_color_mode_changed.connect(self._on_text_color_mode_changed)
        self.floating_ball.region_bg_style_changed.connect(self._on_region_bg_style_changed)
        self.floating_ball.app_mode_changed.connect(self._on_app_mode_changed)
        self.floating_ball.region_mode_requested.connect(self._on_region_mode_requested)
        self.floating_ball.fullscreen_mode_requested.connect(self._on_fullscreen_mode_requested)
        self.floating_ball.settings_requested.connect(self._on_settings_requested)
        self.floating_ball.pause_toggled.connect(self._on_pause_toggled)
        self.floating_ball.local_mode_toggled.connect(self._on_local_mode_toggled)
        self.floating_ball.exit_requested.connect(self.shutdown_and_quit)

        # RegionSelector events
        self.region_selector.region_selected.connect(self._on_region_selected)
        self.region_selector.selection_cancelled.connect(self._on_selection_cancelled)

        # Global Hotkeys (Ctrl+Alt+G, Alt+Q, Esc/Tab snapshot dismiss, Ctrl+Alt+H/D/T/Esc)
        self.hotkey_manager.toggle_app_mode_requested.connect(self._on_toggle_app_mode_requested)
        self.hotkey_manager.snapshot_requested.connect(self._on_snapshot_requested)
        self.hotkey_manager.snapshot_dismiss_requested.connect(self._on_snapshot_dismiss_requested)
        self.hotkey_manager.toggle_ball_requested.connect(self._on_toggle_ball_requested)
        self.hotkey_manager.pause_requested.connect(self._on_pause_requested)
        self.hotkey_manager.resume_requested.connect(self._on_resume_requested)
        self.hotkey_manager.exit_requested.connect(self.shutdown_and_quit)

    def start(self) -> None:
        """Show the floating ball and register global hotkeys."""
        self.hotkey_manager.start()
        self.floating_ball.show()
        self.floating_ball.raise_()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    @pyqtSlot(list, float)
    def _on_blocks_ready(self, blocks: list, dpr: float) -> None:
        if self._shutting_down or self._is_game_mode() or not self.pipeline.is_active or not self.pipeline.is_output_current():
            return
        self.overlay.set_blocks(blocks, dpr)

    @pyqtSlot()
    def _on_clear_requested(self) -> None:
        if self._shutting_down or self._is_game_mode():
            return
        self.overlay.clear_blocks()

    @pyqtSlot(str)
    def _on_movie_status_changed(self, status: str) -> None:
        if not self._is_game_mode():
            self.floating_ball.set_status(status)

    @pyqtSlot(list, float)
    def _on_game_blocks_ready(self, blocks: list, dpr: float) -> None:
        if self._shutting_down or not self._is_game_mode() or not self.game_pipeline.is_active or not self.game_pipeline.is_output_current():
            return
        self.game_overlay.set_blocks(blocks, dpr)

    @pyqtSlot()
    def _on_game_clear_requested(self) -> None:
        if self._shutting_down or not self._is_game_mode():
            return
        self.game_overlay.clear_blocks()

    @pyqtSlot(str)
    def _on_game_status_changed(self, status: str) -> None:
        if self._is_game_mode():
            self.floating_ball.set_status(status)

    @pyqtSlot(str)
    def _on_pipeline_error(self, message: str) -> None:
        logger.warning("Pipeline error: %s", message)

    @pyqtSlot(object)
    def _on_language_changed(self, lang: SourceLang) -> None:
        new_lang = SourceLang.from_value(lang)
        if self.config.source_lang == new_lang:
            return
        self.config.source_lang = new_lang
        try:
            self.config_manager.save(self.config)
        except OSError as exc:
            logger.warning("Failed to save language preference: %s", exc)
        self.pipeline.update_config(self.config)
        self.game_pipeline.update_config(self.config)

    @pyqtSlot(str)
    def _on_text_color_mode_changed(self, mode: str) -> None:
        self.config.text_color_mode = str(mode or "original")
        self.overlay.set_text_color_mode(self.config.text_color_mode)
        self.game_overlay.set_text_color_mode(self.config.text_color_mode)
        self.floating_ball.set_text_color_mode(self.config.text_color_mode)
        try:
            self.config_manager.save(self.config)
        except OSError as exc:
            logger.warning("Failed to save text_color_mode preference: %s", exc)

    @pyqtSlot(str)
    def _on_region_bg_style_changed(self, style: str) -> None:
        self.config.region_bg_style = str(style or "frosted_dark")
        self.overlay.set_region_bg_style(self.config.region_bg_style)
        self.floating_ball.set_region_bg_style(self.config.region_bg_style)
        try:
            self.config_manager.save(self.config)
        except OSError as exc:
            logger.warning("Failed to save region_bg_style preference: %s", exc)

    @pyqtSlot()
    def _on_toggle_app_mode_requested(self) -> None:
        if self._shutting_down:
            return
        next_mode = "movie" if self._is_game_mode() else "game"
        self._on_app_mode_changed(next_mode)

    @pyqtSlot()
    def _on_snapshot_requested(self) -> None:
        """Alt+Q: On-Demand Snapshot toggle for Game Mode (works even with Auto-Scan paused/idle)."""
        if self._shutting_down or not self._is_game_mode():
            return
        if self.game_pipeline.is_snapshot_pinned:
            self._on_snapshot_dismiss_requested()
            return

        dpr, origin = _primary_screen_metrics()
        self.game_overlay.sync_screen_geometry()
        self.game_overlay.clear_overlay(clear_region=False)

        region_tuple: tuple[int, int, int, int] | None = None
        if (
            self.game_pipeline.mode == TranslateMode.REGION
            and self._active_region_rect is not None
            and not self._active_region_rect.isEmpty()
        ):
            r = self._active_region_rect
            region_tuple = (r.x(), r.y(), r.width(), r.height())
            self.game_overlay.set_active_region(r, flash_ms=0)
        else:
            self.game_overlay.set_active_region(None, flash_ms=0)

        self.game_overlay.show()
        self.game_pipeline.trigger_snapshot(
            dpr=dpr,
            region_logical=region_tuple,
            screen_origin_logical=origin,
        )

    @pyqtSlot()
    def _on_snapshot_dismiss_requested(self) -> None:
        """Esc / Tab / second Alt+Q: immediately dismiss pinned Game Mode snapshot overlay."""
        if self._shutting_down or not self._is_game_mode():
            return
        if not self.game_pipeline.is_snapshot_pinned:
            return
        self.game_pipeline.dismiss_snapshot()
        self.game_overlay.clear_overlay(clear_region=False)
        if self.game_pipeline.mode == TranslateMode.IDLE or self.game_pipeline.is_paused:
            self.game_overlay.hide()

    @pyqtSlot(str)
    def _on_app_mode_changed(self, mode: str) -> None:
        normalized = str(mode or "movie").strip().lower()
        if normalized not in VALID_APP_MODES:
            normalized = "movie"
        if normalized == self.config.app_mode:
            return

        prev_pipeline = self._active_pipeline()
        prev_overlay = self._active_overlay()
        was_active = prev_pipeline.is_active
        prev_translate_mode = prev_pipeline.mode

        # Pause and hide previous mode cleanly
        prev_pipeline.pause()
        prev_overlay.clear_overlay(clear_region=False)
        prev_overlay.hide()

        self.config.app_mode = normalized
        try:
            self.config_manager.save(self.config)
        except OSError as exc:
            logger.warning("Failed to save app_mode preference: %s", exc)

        self.floating_ball.set_app_mode(self.config.app_mode)
        logger.info("Switched LumenTrans app_mode -> %s", self.config.app_mode)

        # Seamlessly resume in the newly selected mode if translation was running
        if was_active:
            dpr, origin = _primary_screen_metrics()
            new_overlay = self._active_overlay()
            new_pipeline = self._active_pipeline()
            new_overlay.sync_screen_geometry()
            new_overlay.clear_overlay(clear_region=False)
            if (
                prev_translate_mode == TranslateMode.REGION
                and self._active_region_rect is not None
                and not self._active_region_rect.isEmpty()
            ):
                new_overlay.set_active_region(self._active_region_rect)
                new_overlay.show()
                new_pipeline.start_region(
                    region_logical=(
                        self._active_region_rect.x(),
                        self._active_region_rect.y(),
                        self._active_region_rect.width(),
                        self._active_region_rect.height(),
                    ),
                    dpr=dpr,
                    screen_origin_logical=origin,
                )
            else:
                new_overlay.set_active_region(None)
                new_overlay.show()
                new_pipeline.start_fullscreen(dpr=dpr)
            if self.floating_ball.isVisible():
                self.floating_ball.raise_()
        else:
            self.floating_ball.set_status("idle")

    @pyqtSlot()
    def _on_toggle_ball_requested(self) -> None:
        if self._shutting_down:
            return
        self.floating_ball.toggle_visibility()

    @pyqtSlot()
    def _on_region_mode_requested(self) -> None:
        active_pipe = self._active_pipeline()
        self._was_active_before_select = active_pipe.is_active
        if self._was_active_before_select:
            active_pipe.pause()
        self.floating_ball.hide_completely()
        self.overlay.clear_overlay(clear_region=False)
        self.overlay.hide()
        self.game_overlay.clear_overlay(clear_region=False)
        self.game_overlay.hide()
        self.region_selector.start_selection()

    @pyqtSlot(QRect)
    def _on_region_selected(self, rect: QRect) -> None:
        self._was_active_before_select = False
        normalized = QRect(rect).normalized()
        if normalized.width() < 2 or normalized.height() < 2:
            self.floating_ball.show_ball()
            return

        dpr, origin = _primary_screen_metrics()
        self._active_region_rect = normalized

        self.floating_ball.hide_completely()
        active_overlay = self._active_overlay()
        active_pipe = self._active_pipeline()
        active_overlay.sync_screen_geometry()
        active_overlay.clear_overlay(clear_region=False)
        active_overlay.set_active_region(normalized)
        active_overlay.show()

        active_pipe.start_region(
            region_logical=(
                normalized.x(),
                normalized.y(),
                normalized.width(),
                normalized.height(),
            ),
            dpr=dpr,
            screen_origin_logical=origin,
        )

    @pyqtSlot()
    def _on_selection_cancelled(self) -> None:
        was_active = self._was_active_before_select
        self._was_active_before_select = False
        self.floating_ball.show_ball()
        if was_active:
            self._on_resume_requested()

    @pyqtSlot()
    def _on_fullscreen_mode_requested(self) -> None:
        self._was_active_before_select = False
        self._active_region_rect = None
        dpr, _origin = _primary_screen_metrics()

        self.floating_ball.hide_completely()
        self.overlay.clear_overlay(clear_region=True)
        self.overlay.hide()
        self.game_overlay.clear_overlay(clear_region=True)
        self.game_overlay.hide()

        active_overlay = self._active_overlay()
        active_pipe = self._active_pipeline()
        active_overlay.sync_screen_geometry()
        active_overlay.set_active_region(None)
        active_overlay.show()

        active_pipe.start_fullscreen(dpr=dpr)

    @pyqtSlot()
    def _on_settings_requested(self) -> None:
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return

        dialog = SettingsDialog(
            config=self.config,
            test_callback=self.pipeline.test_connection,
        )
        dialog.config_saved.connect(self._on_config_saved)
        self._settings_dialog = dialog
        try:
            dialog.exec()
        finally:
            self._settings_dialog = None

    @pyqtSlot(object)
    def _on_config_saved(self, new_cfg: AppConfig) -> None:
        prev_app_mode = self.config.app_mode
        new_app_mode = new_cfg.app_mode
        self.config = AppConfig.from_dict(new_cfg.to_dict())
        try:
            self.config_manager.save(self.config)
        except OSError as exc:
            logger.warning("Failed to save config.json: %s", exc)

        self.overlay.set_opacity(self.config.overlay_opacity)
        self.overlay.set_text_color_mode(self.config.text_color_mode)
        self.overlay.set_region_bg_style(self.config.region_bg_style)
        self.game_overlay.set_opacity(self.config.overlay_opacity)
        self.game_overlay.set_text_color_mode(self.config.text_color_mode)
        self.floating_ball.set_api_key_warning(self.config.needs_api_key_notice())
        self.floating_ball.set_local_mode(self.config.use_local_mode)
        self.floating_ball.set_language(self.config.source_lang)
        self.floating_ball.set_text_color_mode(self.config.text_color_mode)
        self.floating_ball.set_region_bg_style(self.config.region_bg_style)
        self.floating_ball.set_app_mode(self.config.app_mode)
        self.pipeline.update_config(self.config)
        self.game_pipeline.update_config(self.config)

        if prev_app_mode != new_app_mode:
            # Handle live mode switch if user changed Movie <-> Game in Settings dialog
            self.config.app_mode = prev_app_mode
            self._on_app_mode_changed(new_app_mode)

        stats = self._active_pipeline().get_runtime_stats()
        self.floating_ball.set_runtime_info(
            str(stats.get("source_label", "")),
            int(stats.get("requests_today", 0)),
        )

    @pyqtSlot(bool)
    def _on_local_mode_toggled(self, enabled: bool) -> None:
        self.config.use_local_mode = bool(enabled)
        try:
            self.config_manager.save(self.config)
        except OSError as exc:
            logger.warning("Failed to save local mode preference: %s", exc)

        self.floating_ball.set_local_mode(self.config.use_local_mode)
        self.floating_ball.set_api_key_warning(self.config.needs_api_key_notice())
        self.pipeline.update_config(self.config)
        self.game_pipeline.update_config(self.config)
        stats = self._active_pipeline().get_runtime_stats()
        self.floating_ball.set_runtime_info(
            str(stats.get("source_label", "")),
            int(stats.get("requests_today", 0)),
        )

    @pyqtSlot()
    def _on_pause_toggled(self) -> None:
        if self._active_pipeline().is_active:
            self._on_pause_requested()
        else:
            self._on_resume_requested()

    @pyqtSlot()
    def _on_pause_requested(self) -> None:
        self.pipeline.pause()
        self.game_pipeline.pause()
        self.overlay.clear_overlay(clear_region=False)
        self.overlay.hide()
        self.game_overlay.clear_overlay(clear_region=False)
        self.game_overlay.hide()

    @pyqtSlot()
    def _on_resume_requested(self) -> None:
        if self._shutting_down:
            return
        dpr, _origin = _primary_screen_metrics()

        active_overlay = self._active_overlay()
        active_pipe = self._active_pipeline()

        active_overlay.sync_screen_geometry()
        active_overlay.clear_overlay(clear_region=False)

        if (
            active_pipe.last_active_mode == TranslateMode.REGION
            and self._active_region_rect is not None
            and not self._active_region_rect.isEmpty()
        ):
            active_overlay.set_active_region(self._active_region_rect)
        else:
            active_overlay.set_active_region(None)

        active_overlay.show()
        if self.floating_ball.isVisible():
            self.floating_ball.raise_()
        active_pipe.resume(dpr=dpr)

    @pyqtSlot()
    def shutdown_and_quit(self) -> None:
        """Immediate (<0.5s) clean shutdown for Ctrl+Alt+Esc, Exit menu, or SIGINT."""
        if self._shutting_down:
            return
        self._shutting_down = True

        try:
            self.hotkey_manager.stop()
        except Exception:
            pass

        try:
            self.pipeline.shutdown()
        except Exception:
            pass

        try:
            self.game_pipeline.shutdown()
        except Exception:
            pass

        if self._settings_dialog is not None:
            try:
                self._settings_dialog.reject()
                self._settings_dialog.close()
            except Exception:
                pass
            self._settings_dialog = None

        try:
            self.region_selector.hide()
            self.region_selector.close()
        except Exception:
            pass

        try:
            self.overlay.clear_overlay(clear_region=True)
            self.overlay.hide()
            self.overlay.close()
        except Exception:
            pass

        try:
            self.game_overlay.clear_overlay(clear_region=True)
            self.game_overlay.hide()
            self.game_overlay.close()
        except Exception:
            pass

        try:
            self.floating_ball.close_all()
        except Exception:
            pass

        app = QApplication.instance()
        if app is not None:
            app.quit()


def main() -> int:
    _configure_logging()

    # Must be set before creating QApplication for sharp per-monitor Windows HiDPI rendering.
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setApplicationName("LumenTrans")
    app.setQuitOnLastWindowClosed(False)

    controller = LumenTransApp()
    controller.start()

    # Keep Python signal handling responsive during Qt's event loop so Ctrl+C exits cleanly.
    sigint_timer = QTimer()
    sigint_timer.setInterval(250)
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start()

    def _handle_sigint(_signum: int, _frame: object) -> None:
        QTimer.singleShot(0, controller.shutdown_and_quit)

    try:
        signal.signal(signal.SIGINT, _handle_sigint)
    except (ValueError, OSError):
        pass

    app.aboutToQuit.connect(controller.shutdown_and_quit)

    try:
        return int(app.exec())
    finally:
        sigint_timer.stop()
        controller.shutdown_and_quit()


if __name__ == "__main__":
    sys.exit(main())
