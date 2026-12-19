from __future__ import annotations

import logging
import threading
import time
from typing import Any

from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot

logger = logging.getLogger(__name__)

KEYBOARD_HOTKEY_COMBOS: tuple[tuple[str, str], ...] = (
    ("ctrl+alt+esc", "exit"),
    ("ctrl+alt+h", "toggle_ball"),
    ("ctrl+alt+d", "pause"),
    ("ctrl+alt+t", "resume"),
    ("ctrl+alt+g", "toggle_app_mode"),
    ("alt+q", "snapshot"),
)

PYNPUT_HOTKEY_COMBOS: tuple[tuple[str, str], ...] = (
    ("<ctrl>+<alt>+<esc>", "exit"),
    ("<ctrl>+<alt>+h", "toggle_ball"),
    ("<ctrl>+<alt>+d", "pause"),
    ("<ctrl>+<alt>+t", "resume"),
    ("<ctrl>+<alt>+g", "toggle_app_mode"),
    ("<alt>+q", "snapshot"),
)


class HotkeyManager(QObject):
    """Global Windows hotkey manager with main-thread Qt signal dispatch.

    Hotkeys:
      - ``ctrl+alt+h``   -> ``toggle_ball_requested``
      - ``ctrl+alt+d``   -> ``pause_requested``
      - ``ctrl+alt+t``   -> ``resume_requested``
      - ``ctrl+alt+g``   -> ``toggle_app_mode_requested``
      - ``alt+q``        -> ``snapshot_requested`` (Game Mode On-Demand Snapshot)
      - ``esc`` / ``tab``-> ``snapshot_dismiss_requested`` (non-suppressing dismiss for pinned snapshot)
      - ``ctrl+alt+esc`` -> ``exit_requested``
    """

    toggle_ball_requested = pyqtSignal()
    exit_requested = pyqtSignal()
    pause_requested = pyqtSignal()
    resume_requested = pyqtSignal()
    toggle_app_mode_requested = pyqtSignal()
    snapshot_requested = pyqtSignal()
    snapshot_dismiss_requested = pyqtSignal()

    # Internal signals queued onto self (Qt Main Thread) so even plain Python
    # callbacks connected to the public signals execute on the Qt Main Thread.
    _internal_trigger = pyqtSignal(str)

    _DEBOUNCE_SECONDS = 0.25

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.RLock()
        self._running = False
        self._backend: str | None = None
        self._keyboard_mod: Any = None
        self._keyboard_handles: list[Any] = []
        self._keyboard_key_hooks: list[Any] = []
        self._registered_combos: list[str] = []
        self._pynput_listener: Any = None
        self._last_fired: dict[str, float] = {}

        self._internal_trigger.connect(
            self._dispatch_on_main_thread,
            Qt.ConnectionType.QueuedConnection,
        )

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def backend(self) -> str | None:
        with self._lock:
            return self._backend

    @property
    def registered_combos(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._registered_combos)

    def start(self) -> bool:
        """Register global hotkeys. Tries ``keyboard`` first, then optional ``pynput`` fallback."""
        with self._lock:
            if self._running:
                return True

            if self._start_keyboard_backend():
                self._running = True
                self._backend = "keyboard"
                return True

            if self._start_pynput_backend():
                self._running = True
                self._backend = "pynput"
                return True

            logger.warning("Global hotkeys could not be registered (neither keyboard nor pynput succeeded).")
            return False

    def stop(self) -> None:
        """Cleanly unregister only this manager's hotkey hooks without hanging on exit."""
        with self._lock:
            self._running = False
            backend = self._backend
            self._backend = None

            handles = list(self._keyboard_handles)
            self._keyboard_handles.clear()
            key_hooks = list(self._keyboard_key_hooks)
            self._keyboard_key_hooks.clear()
            self._registered_combos.clear()
            kb_mod = self._keyboard_mod
            self._keyboard_mod = None

            listener = self._pynput_listener
            self._pynput_listener = None

        if backend == "keyboard" and kb_mod is not None:
            for handle in handles:
                try:
                    kb_mod.remove_hotkey(handle)
                except Exception as exc:
                    logger.debug("Ignoring error removing keyboard hotkey handle %r: %s", handle, exc)
            for hook in key_hooks:
                try:
                    kb_mod.unhook(hook)
                except Exception as exc:
                    logger.debug("Ignoring error removing keyboard key hook %r: %s", hook, exc)

        if listener is not None:
            try:
                listener.stop()
            except Exception as exc:
                logger.debug("Ignoring error stopping pynput listener: %s", exc)

    # ------------------------------------------------------------------
    # Backends
    # ------------------------------------------------------------------

    def _start_keyboard_backend(self) -> bool:
        try:
            import keyboard  # type: ignore[import-untyped]
        except Exception as exc:
            logger.debug("keyboard library unavailable: %s", exc)
            return False

        registered: list[Any] = []
        combos_done: list[str] = []
        try:
            for combo, action in KEYBOARD_HOTKEY_COMBOS:
                handle = keyboard.add_hotkey(
                    combo,
                    lambda act=action: self._schedule_action(act),
                    suppress=False,
                )
                registered.append(handle)
                combos_done.append(combo)
        except Exception as exc:
            logger.warning("Failed to register hotkeys with keyboard library: %s", exc)
            for handle in registered:
                try:
                    keyboard.remove_hotkey(handle)
                except Exception:
                    pass
            return False

        key_hooks: list[Any] = []
        for dismiss_key in ("esc", "tab"):
            try:
                hook = keyboard.on_press_key(
                    dismiss_key,
                    lambda _evt, act="snapshot_dismiss": self._schedule_action(act),
                    suppress=False,
                )
                key_hooks.append(hook)
            except Exception as exc:
                logger.debug("Optional dismiss key hook %r unavailable: %s", dismiss_key, exc)

        self._keyboard_mod = keyboard
        self._keyboard_handles = registered
        self._keyboard_key_hooks = key_hooks
        self._registered_combos = combos_done
        return True

    def _start_pynput_backend(self) -> bool:
        try:
            from pynput import keyboard as pynput_keyboard  # type: ignore[import-untyped]
        except Exception as exc:
            logger.debug("pynput fallback unavailable: %s", exc)
            return False

        try:
            mapping = {
                combo: (lambda act=action: self._schedule_action(act))
                for combo, action in PYNPUT_HOTKEY_COMBOS
            }
            listener = pynput_keyboard.GlobalHotKeys(mapping)
            listener.daemon = True
            listener.start()
        except Exception as exc:
            logger.warning("Failed to start pynput GlobalHotKeys fallback: %s", exc)
            return False

        self._pynput_listener = listener
        self._registered_combos = [combo for combo, _ in KEYBOARD_HOTKEY_COMBOS]
        return True

    # ------------------------------------------------------------------
    # Thread-safe Qt dispatch
    # ------------------------------------------------------------------

    def _schedule_action(self, action: str) -> None:
        now = time.monotonic()
        with self._lock:
            if not self._running:
                return
            last = self._last_fired.get(action, 0.0)
            if (now - last) < self._DEBOUNCE_SECONDS:
                return
            self._last_fired[action] = now

        try:
            self._internal_trigger.emit(action)
        except RuntimeError:
            # QObject already destroyed during shutdown.
            pass

    @pyqtSlot(str)
    def _dispatch_on_main_thread(self, action: str) -> None:
        if action == "exit":
            self.exit_requested.emit()
        elif action == "toggle_ball":
            self.toggle_ball_requested.emit()
        elif action == "pause":
            self.pause_requested.emit()
        elif action == "resume":
            self.resume_requested.emit()
        elif action == "toggle_app_mode":
            self.toggle_app_mode_requested.emit()
        elif action == "snapshot":
            self.snapshot_requested.emit()
        elif action == "snapshot_dismiss":
            self.snapshot_dismiss_requested.emit()
