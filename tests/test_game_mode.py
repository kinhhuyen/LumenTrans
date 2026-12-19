from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtCore import QCoreApplication, QRect, Qt
from PyQt6.QtWidgets import QApplication

import cache_manager as cache_manager_mod
from cache_manager import CacheManager
from config_manager import ConfigManager
from floating_ball import FloatingBall
from hotkey_manager import KEYBOARD_HOTKEY_COMBOS
import main as main_mod
from models import AppConfig, BBox, OCRLine, SourceLang, TranslateMode, TranslatedBlock
from settings_dialog import SettingsDialog
from strategies.game_mode import (
    GAME_FULLSCREEN_MAX_OCR_WIDTH,
    GAME_SNAPSHOT_MAX_OCR_WIDTH,
    GameHUDBlock,
    GameOverlayCanvas,
    GameTranslationPipeline,
    HUDStabilizer,
    ShortTermHUDCache,
    classify_block_background,
    compute_hud_font_and_rect,
    compute_paragraph_font_and_rect,
    detect_panel_bounds,
    extract_bbox_gray_patch,
    filter_game_short_noise_lines,
    is_gamepad_or_button_icon,
    merge_hud_lines,
    sample_hud_edge_colors,
)

_APP: QApplication | None = None


def _ensure_qapp() -> QApplication:
    global _APP
    existing = QApplication.instance()
    if existing is not None:
        return existing  # type: ignore[return-value]
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    _APP = QApplication(["lumentrans-game-mode-test"])
    _APP.setQuitOnLastWindowClosed(False)
    return _APP


class TestGameMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _ensure_qapp()

    def test_01_gamepad_and_hotkey_icon_protection(self) -> None:
        protected_samples = [
            OCRLine("LT", BBox(500, 100, 28, 22), 0.96),
            OCRLine("RT", BBox(500, 132, 28, 22), 0.96),
            OCRLine("LB", BBox(500, 164, 28, 22), 0.96),
            OCRLine("RB", BBox(500, 196, 28, 22), 0.96),
            OCRLine("LS", BBox(500, 228, 28, 22), 0.96),
            OCRLine("RS", BBox(500, 260, 28, 22), 0.96),
            OCRLine("L1", BBox(500, 292, 26, 22), 0.96),
            OCRLine("R3", BBox(500, 324, 26, 22), 0.96),
            OCRLine("B", BBox(500, 356, 20, 22), 0.96),
            OCRLine("A", BBox(500, 388, 20, 22), 0.96),
            OCRLine("E", BBox(500, 420, 20, 22), 0.96),
            OCRLine("[F]", BBox(500, 452, 26, 22), 0.96),
        ]
        for ln in protected_samples:
            self.assertTrue(
                is_gamepad_or_button_icon(ln),
                f"Expected button icon to be protected: {ln.text!r}",
            )

        normal_commands = [
            OCRLine("Aim", BBox(410, 100, 50, 22), 0.95),
            OCRLine("Shoot", BBox(400, 132, 60, 22), 0.95),
            OCRLine("Dodge Roll", BBox(360, 164, 100, 22), 0.95),
            OCRLine("攻击", BBox(400, 196, 48, 22), 0.95),
        ]
        for ln in normal_commands:
            self.assertFalse(
                is_gamepad_or_button_icon(ln),
                f"Normal HUD command must NOT be treated as button icon: {ln.text!r}",
            )

    def test_02_hud_merger_line_level_and_right_aligned_column(self) -> None:
        # Classic game HUD: vertically stacked commands right-aligned next to LT/RT/B/RS icons
        # Also includes two fragments on the same horizontal row ("Heavy" + "Attack")
        frame = BBox(0, 0, 1920, 1080)
        lines = [
            OCRLine("Aim", BBox(1770, 500, 50, 24), 0.95),
            OCRLine("LT", BBox(1830, 500, 28, 24), 0.97),
            OCRLine("Heavy", BBox(1690, 532, 62, 24), 0.95),
            OCRLine("Attack", BBox(1760, 532, 60, 24), 0.95),
            OCRLine("RT", BBox(1830, 532, 28, 24), 0.97),
            OCRLine("Dodge", BBox(1755, 564, 65, 24), 0.95),
            OCRLine("B", BBox(1832, 564, 22, 24), 0.97),
            OCRLine("Lock On", BBox(1740, 596, 80, 24), 0.95),
            OCRLine("RS", BBox(1830, 596, 28, 24), 0.97),
        ]

        groups, buttons = merge_hud_lines(lines, SourceLang.EN, frame_bbox=frame)

        # 4 separate HUD command lines (NEVER merged vertically, NEVER merged with LT/RT/B/RS)
        self.assertEqual(len(groups), 4)
        self.assertEqual(len(buttons), 4)
        self.assertEqual([g.block.text for g in groups], ["Aim", "Heavy Attack", "Dodge", "Lock On"])

        # Every command line sits left of a button icon column -> must align right & expand left!
        for grp in groups:
            self.assertEqual(grp.align, "right", f"Expected right align for {grp.block.text}")
            self.assertEqual(grp.expand_dir, "left", f"Expected leftward expansion for {grp.block.text}")
            self.assertGreater(grp.max_expand_left_px, 200)
            self.assertLessEqual(grp.max_expand_right_px, 12)

    def test_03_single_line_layout_leftward_expansion_and_min_shrink(self) -> None:
        # Original English "Aim" box [x=1770..1820] with button icon at x=1830 (right edge anchored!)
        base_rect = QRect(1770, 500, 50, 24)
        core_rect, text_rect, font_px, final_text = compute_hud_font_and_rect(
            text="Ngắm bắn mục tiêu",
            base_rect=base_rect,
            align="right",
            expand_dir="left",
            max_expand_left=300,
            max_expand_right=4,
            canvas_w=1920,
            canvas_h=1080,
        )

        # Right edge stays anchored (base_rect.right() + pad_x = 1820 + 3 = 1823), NEVER crosses x=1830 button
        self.assertLessEqual(core_rect.left() + core_rect.width(), 1825)
        # Expanded to the left to fit Vietnamese text cleanly on 1 line
        self.assertLess(core_rect.left(), base_rect.left())
        # Font size matches ~0.82 * 24 = 20px (within 75%-100% of original height ratio)
        self.assertGreaterEqual(font_px, 15)
        self.assertLessEqual(font_px, 22)
        self.assertEqual(final_text, "Ngắm bắn mục tiêu")

        # When expansion space is constrained, font shrinks gently down to at least 75% (never < 75%)
        base_small = QRect(100, 100, 70, 24)
        _c2, _t2, shrunk_px, _txt2 = compute_hud_font_and_rect(
            text="Cụm từ tiếng Việt rất dài vượt khung",
            base_rect=base_small,
            align="left",
            expand_dir="right",
            max_expand_left=0,
            max_expand_right=10,
            canvas_w=1920,
            canvas_h=1080,
        )
        base_target = int(round(24 * 0.82))  # 20
        self.assertGreaterEqual(shrunk_px, int(round(base_target * 0.75)))

    def test_04_edge_color_sampling_2px_and_opaque_core(self) -> None:
        # Dark slate HUD strip RGB(28, 34, 46) -> BGR(46, 34, 28) with white text strokes inside
        img_bgr = np.zeros((100, 240, 3), dtype=np.uint8)
        img_bgr[:, :] = (46, 34, 28)
        img_bgr[42:58, 60:180] = (255, 255, 255)

        bg_rgb, fg_rgb = sample_hud_edge_colors(img_bgr, BBox(56, 38, 130, 24))
        self.assertLessEqual(abs(bg_rgb[0] - 28), 3)
        self.assertLessEqual(abs(bg_rgb[1] - 34), 3)
        self.assertLessEqual(abs(bg_rgb[2] - 46), 3)
        self.assertEqual(fg_rgb, (255, 255, 255))

        # Verify GameOverlayCanvas keeps high core opacity (232..245) to cover white text underneath
        canvas = GameOverlayCanvas()
        canvas.set_opacity(180)
        self.assertGreaterEqual(canvas._effective_core_alpha(), 232)
        canvas.set_opacity(245)
        self.assertLessEqual(canvas._effective_core_alpha(), 245)
        canvas.close()

    def test_05_anti_flicker_and_short_term_hud_cache(self) -> None:
        hud_cache = ShortTermHUDCache(max_items=64, ttl_seconds=600.0)
        hud_cache.set(SourceLang.EN, "Heavy Attack", "Đánh mạnh")
        self.assertEqual(hud_cache.get(SourceLang.EN, "  heavy   attack "), "Đánh mạnh")

        stabilizer = HUDStabilizer(similarity_threshold=0.85, max_coord_delta_px=5)
        prev_block = GameHUDBlock(
            id=0,
            original_text="Heavy Attack",
            translated_text="Đánh mạnh",
            bbox=BBox(1700, 530, 120, 24),
            bg_color=(28, 34, 46),
            fg_color=(255, 255, 255),
            align="right",
            expand_dir="left",
            locked_font_px=20,
        )
        stabilizer.commit([prev_block])

        # Next frame: OCR drifts by 2px and has minor punctuation noise ("Heavy Attack.") -> >= 85% similar
        jittered_cand = GameHUDBlock(
            id=0,
            original_text="Heavy Attack.",
            translated_text="",
            bbox=BBox(1702, 531, 120, 24),
            bg_color=(40, 42, 50),
            fg_color=(240, 240, 240),
            align="right",
            expand_dir="left",
        )
        stabilized, needs_tr, unchanged = stabilizer.match_previous([jittered_cand])
        self.assertTrue(unchanged)
        self.assertEqual(needs_tr, [])
        self.assertEqual(stabilized[0].bbox, prev_block.bbox)
        self.assertEqual(stabilized[0].locked_font_px, 20)
        self.assertEqual(stabilized[0].translated_text, "Đánh mạnh")

        # Next frame: HUD text changes completely -> must request translation
        changed_cand = GameHUDBlock(
            id=0,
            original_text="Parry Strike",
            translated_text="",
            bbox=BBox(1700, 530, 120, 24),
        )
        _stab2, needs_tr2, unchanged2 = stabilizer.match_previous([changed_cand])
        self.assertFalse(unchanged2)
        self.assertEqual(len(needs_tr2), 1)
        self.assertEqual(needs_tr2[0].original_text, "Parry Strike")

    def test_06_game_pipeline_end_to_end_and_app_mode_switching(self) -> None:
        # Verify Ctrl+Alt+G is registered in hotkey combos
        combos = dict(KEYBOARD_HOTKEY_COMBOS)
        self.assertEqual(combos.get("ctrl+alt+g"), "toggle_app_mode")

        # Verify AppConfig defaults to "movie" and preserves "game"
        default_cfg = AppConfig()
        self.assertEqual(default_cfg.app_mode, "movie")
        game_cfg = AppConfig.from_dict({"app_mode": "game", "use_local_mode": True})
        self.assertEqual(game_cfg.app_mode, "game")
        self.assertTrue(game_cfg.use_local_mode)

        # Verify SettingsDialog round-trips app_mode independently of use_local_mode
        dlg = SettingsDialog(game_cfg)
        built = dlg.build_config()
        self.assertEqual(built.app_mode, "game")
        self.assertTrue(built.use_local_mode)
        dlg.close()

        # Verify FloatingBall exposes app_mode state & signal
        ball = FloatingBall(initial_lang=SourceLang.EN)
        ball.set_app_mode("game")
        self.assertIn("Game Mode", ball.toolTip())
        self.assertIn("Ctrl + Alt + G", ball.toolTip())
        ball.close_all()

        # Verify GameTranslationPipeline translates HUD lines while skipping button icons
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = CacheManager(db_path=Path(tmpdir) / "game_pipe.db")
            cfg = AppConfig(source_lang=SourceLang.EN, provider="free_fallback", app_mode="game")
            fake_frame = np.full((120, 320, 3), 30, dtype=np.uint8)

            mock_capturer = MagicMock()
            mock_capturer.get_primary_monitor_bbox.return_value = BBox(0, 0, 1920, 1080)
            mock_capturer.capture_region.return_value = fake_frame
            mock_capturer.capture_fullscreen.return_value = (fake_frame, BBox(0, 0, 1920, 1080))

            mock_ocr = MagicMock()
            mock_ocr.recognize.return_value = [
                OCRLine("Aim", BBox(160, 120, 48, 22), 0.96),
                OCRLine("LT", BBox(218, 120, 26, 22), 0.98),
                OCRLine("Dodge", BBox(150, 152, 58, 22), 0.96),
                OCRLine("B", BBox(220, 152, 20, 22), 0.98),
            ]

            mock_translator = MagicMock()
            mock_translator.cache = temp_cache
            mock_translator.translate_blocks.side_effect = lambda blks, _lang: [
                TranslatedBlock(
                    id=b.id,
                    original_text=b.text,
                    translated_text={"Aim": "Ngắm", "Dodge": "Né"}[b.text],
                    bbox=b.bbox,
                    bg_color=b.bg_color,
                    fg_color=b.fg_color,
                )
                for b in blks
            ]

            game_pipe = GameTranslationPipeline(
                config=cfg,
                capturer=mock_capturer,
                ocr_engine=mock_ocr,
                translator=mock_translator,
                cache=temp_cache,
                api_debounce_sec=0.0,
            )

            received: list[tuple[list[GameHUDBlock], float]] = []
            game_pipe.blocks_ready.connect(
                lambda blks, dpr: received.append((blks, dpr)),
                Qt.ConnectionType.QueuedConnection,
            )

            game_pipe.start_region((100, 100, 320, 120), dpr=1.0, screen_origin_logical=(0, 0))
            deadline = time.monotonic() + 1.5
            while not received and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            self.assertGreaterEqual(len(received), 1)
            out_blocks = received[0][0]
            self.assertEqual([b.translated_text for b in out_blocks], ["Ngắm", "Né"])
            self.assertTrue(all(b.align == "right" for b in out_blocks))
            self.assertTrue(all(b.expand_dir == "left" for b in out_blocks))

            # Render into GameOverlayCanvas and verify repaint succeeds cleanly
            game_overlay = GameOverlayCanvas()
            game_overlay.set_blocks(out_blocks, dpr=1.0)
            game_overlay.show()
            QCoreApplication.processEvents()
            game_overlay.repaint()
            QCoreApplication.processEvents()
            self.assertEqual(len(game_overlay.prepared_lines), 2)
            game_overlay.close()

            game_pipe.shutdown()
            temp_cache.close()

        # Verify LumenTransApp switches cleanly between Movie Mode and Game Mode
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = ConfigManager(Path(tmpdir) / "config.json")
            tmp_db = Path(tmpdir) / "translation_cache.db"
            with patch.object(cache_manager_mod, "DEFAULT_CACHE_DB_PATH", tmp_db):
                controller = main_mod.LumenTransApp(config_manager=tmp_cfg)
                self.assertEqual(controller.config.app_mode, "movie")
                self.assertIs(controller._active_pipeline(), controller.pipeline)
                self.assertIs(controller._active_overlay(), controller.overlay)

                controller._on_toggle_app_mode_requested()
                self.assertEqual(controller.config.app_mode, "game")
                self.assertIs(controller._active_pipeline(), controller.game_pipeline)
                self.assertIs(controller._active_overlay(), controller.game_overlay)

                controller._on_toggle_app_mode_requested()
                self.assertEqual(controller.config.app_mode, "movie")
                self.assertIs(controller._active_pipeline(), controller.pipeline)
                self.assertIs(controller._active_overlay(), controller.overlay)

                controller.game_pipeline._owns_translator = True
                controller.shutdown_and_quit()
                QCoreApplication.processEvents()

    def test_07_tooltip_paragraph_grouping_and_locked_width_wordwrap(self) -> None:
        # Dark tooltip box on the left (x=100..360, y=100..210) with 3 tightly-spaced left-aligned lines
        # PLUS single-line HUD commands on the right next to LT/RT icons (must stay separate & right-aligned)
        frame = BBox(0, 0, 1920, 1080)
        img_bgr = np.full((1080, 1920, 3), 180, dtype=np.uint8)
        # Dark tooltip background RGB(18, 22, 30) -> BGR(30, 22, 18)
        img_bgr[80:240, 80:390] = (30, 22, 18)

        lines = [
            # 3-line tooltip description (h=20, v_gap=6 <= 0.45*20=9, left-aligned x=110)
            OCRLine("Restores 50% HP immediately", BBox(110, 100, 240, 20), 0.96),
            OCRLine("and grants brief immunity", BBox(111, 126, 225, 20), 0.95),
            OCRLine("against poison damage.", BBox(109, 152, 205, 20), 0.95),
            # Single-line HUD controls next to LT / RT icons on the right
            OCRLine("Aim", BBox(1770, 500, 50, 22), 0.96),
            OCRLine("LT", BBox(1830, 500, 28, 22), 0.98),
            OCRLine("Fire", BBox(1770, 528, 50, 22), 0.96),
            OCRLine("RT", BBox(1830, 528, 28, 22), 0.98),
        ]

        groups, buttons = merge_hud_lines(
            lines,
            SourceLang.EN,
            frame_bbox=frame,
            image_bgr=img_bgr,
            offset_x=0,
            offset_y=0,
        )

        # Expect 3 groups: 1 merged tooltip paragraph + 2 separate single-line HUD commands
        self.assertEqual(len(groups), 3)
        self.assertEqual(len(buttons), 2)

        para_grp = groups[0]
        self.assertTrue(para_grp.is_paragraph)
        self.assertEqual(para_grp.block.line_count, 3)
        self.assertEqual(para_grp.expand_dir, "none")
        self.assertEqual(para_grp.max_expand_left_px, 0)
        self.assertEqual(para_grp.max_expand_right_px, 0)
        self.assertEqual(
            para_grp.block.text,
            "Restores 50% HP immediately and grants brief immunity against poison damage.",
        )

        # Single-line HUD controls remain untouched (not merged, right-aligned next to LT/RT)
        for hud_grp in groups[1:]:
            self.assertFalse(hud_grp.is_paragraph)
            self.assertEqual(hud_grp.align, "right")
            self.assertEqual(hud_grp.expand_dir, "left")

        # Verify locked-width WordWrap + auto-shrink down to >= 70% (NEVER overflows box width)
        base_rect = QRect(para_grp.block.bbox.x, para_grp.block.bbox.y, para_grp.block.bbox.w, para_grp.block.bbox.h)
        long_vi = (
            "Hồi phục ngay lập tức 50% lượng máu tối đa và ban cho nhân vật trạng thái "
            "miễn nhiễm tạm thời trước toàn bộ sát thương độc trong giao tranh."
        )
        core_rect, text_rect, font_px, final_text = compute_paragraph_font_and_rect(
            text=long_vi,
            base_rect=base_rect,
            line_count=3,
            avg_line_height_logical=20.0,
            canvas_w=1920,
            canvas_h=1080,
        )
        # Hard-locked width: core_rect width <= base_rect.width() + 2 * 4px padding
        self.assertLessEqual(core_rect.width(), base_rect.width() + 8)
        self.assertGreaterEqual(core_rect.left(), base_rect.left() - 4)
        self.assertLessEqual(core_rect.left() + core_rect.width(), base_rect.left() + base_rect.width() + 4)
        # Font shrinks gracefully but never below 70% of base target (20 * 0.82 = 16 -> min 11)
        self.assertGreaterEqual(font_px, int(round(int(round(20 * 0.82)) * 0.70)))
        self.assertTrue(len(final_text) > 10)

        # Verify GameOverlayCanvas renders paragraph block with is_paragraph=True
        canvas = GameOverlayCanvas()
        para_hud = GameHUDBlock(
            id=0,
            original_text=para_grp.block.text,
            translated_text=long_vi,
            bbox=para_grp.block.bbox,
            bg_color=(18, 22, 30),
            fg_color=(248, 250, 252),
            align="left",
            expand_dir="none",
            is_paragraph=True,
            line_count=3,
            avg_line_height=20,
        )
        canvas.set_blocks([para_hud], dpr=1.0)
        canvas.show()
        QCoreApplication.processEvents()
        canvas.repaint()
        QCoreApplication.processEvents()
        self.assertEqual(len(canvas.prepared_lines), 1)
        self.assertTrue(canvas.prepared_lines[0].is_paragraph)
        self.assertLessEqual(canvas.prepared_lines[0].core_rect.width(), base_rect.width() + 8)
        canvas.close()

    def test_08_per_block_instant_ghost_eviction_and_stale_api_discard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = CacheManager(db_path=Path(tmpdir) / "ghost_pipe.db")
            cfg = AppConfig(source_lang=SourceLang.EN, provider="free_fallback", app_mode="game")

            # Frame with 2 distinct regions: Block A (top-left) and Block B (bottom-right tooltip)
            base_frame = np.full((240, 420, 3), 25, dtype=np.uint8)
            frame_holder = [base_frame.copy()]

            mock_capturer = MagicMock()
            mock_capturer.get_primary_monitor_bbox.return_value = BBox(0, 0, 1920, 1080)
            mock_capturer.capture_region.side_effect = lambda _bbox: frame_holder[0].copy()
            mock_capturer.capture_fullscreen.side_effect = lambda: (frame_holder[0].copy(), BBox(0, 0, 420, 240))

            ocr_lines_holder = [
                [
                    OCRLine("Static HUD", BBox(120, 120, 100, 22), 0.96),
                    OCRLine("Sword Tooltip", BBox(260, 220, 130, 22), 0.96),
                ]
            ]
            mock_ocr = MagicMock()
            mock_ocr.recognize.side_effect = lambda *_a, **_kw: list(ocr_lines_holder[0])

            translate_delay = [0.0]

            def slow_or_fast_translate(blks, _lang):
                if translate_delay[0] > 0.0:
                    time.sleep(translate_delay[0])
                mapping = {
                    "Static HUD": "HUD Cố Định",
                    "Sword Tooltip": "Kiếm Thép",
                    "Late Stale Tooltip": "Bóng Ma Trễ",
                }
                return [
                    TranslatedBlock(
                        id=b.id,
                        original_text=b.text,
                        translated_text=mapping.get(b.text, b.text),
                        bbox=b.bbox,
                        bg_color=b.bg_color,
                        fg_color=b.fg_color,
                    )
                    for b in blks
                ]

            mock_translator = MagicMock()
            mock_translator.cache = temp_cache
            mock_translator.translate_blocks.side_effect = slow_or_fast_translate

            pipe = GameTranslationPipeline(
                config=cfg,
                capturer=mock_capturer,
                ocr_engine=mock_ocr,
                translator=mock_translator,
                cache=temp_cache,
                poll_interval_sec=0.03,
                ocr_interval_sec=0.50,  # Long OCR interval so we prove eviction happens in watcher (<70ms), NOT OCR!
                block_change_mad_threshold=12.0,
                api_debounce_sec=0.0,
            )

            emitted_blocks: list[list[GameHUDBlock]] = []
            clear_count = [0]
            pipe.blocks_ready.connect(
                lambda blks, _dpr: emitted_blocks.append(list(blks)),
                Qt.ConnectionType.QueuedConnection,
            )
            pipe.clear_requested.connect(
                lambda: clear_count.__setitem__(0, clear_count[0] + 1),
                Qt.ConnectionType.QueuedConnection,
            )

            pipe.start_region((100, 100, 420, 240), dpr=1.0, screen_origin_logical=(0, 0))

            # Wait for initial 2 blocks to render
            deadline = time.monotonic() + 1.5
            while (not emitted_blocks or len(emitted_blocks[-1]) < 2) and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            self.assertGreaterEqual(len(emitted_blocks), 1)
            self.assertEqual([b.translated_text for b in emitted_blocks[-1]], ["HUD Cố Định", "Kiếm Thép"])

            # 1) Change underlying game pixels ONLY inside Block B ("Sword Tooltip": local x=160..290, y=120..142)
            #    while keeping Block A untouched -> Block B must be evicted in < 150ms WITHOUT waiting for 500ms OCR!
            t0 = time.monotonic()
            changed_frame = base_frame.copy()
            changed_frame[115:150, 155:295] = 220  # Bright game scene replaces closed dark tooltip
            frame_holder[0] = changed_frame
            ocr_lines_holder[0] = [OCRLine("Static HUD", BBox(120, 120, 100, 22), 0.96)]

            deadline = time.monotonic() + 0.30
            while len(emitted_blocks[-1]) != 1 and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            evict_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(
                [b.translated_text for b in emitted_blocks[-1]],
                ["HUD Cố Định"],
                "Only the changed tooltip block should be evicted immediately while static HUD stays!",
            )
            self.assertLess(evict_ms, 250.0, f"Ghost block eviction took too long: {evict_ms:.1f}ms")

            # 2) Change Block A's pixels too -> clear_requested must fire immediately!
            all_changed = changed_frame.copy()
            all_changed[15:50, 15:130] = 230
            frame_holder[0] = all_changed
            ocr_lines_holder[0] = []

            deadline = time.monotonic() + 0.30
            while clear_count[0] == 0 and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            self.assertGreaterEqual(clear_count[0], 1, "clear_requested must fire immediately when last block vanishes")

            # 3) Verify PER-BLOCK stale check in async translation:
            #    - Block X (stationary) IS displayed even if Block Y (moved/vanished) changed!
            #    - Block Y is NOT drawn as a ghost, YET its translation IS saved into SQLite + RAM cache!
            live_frame = np.full((240, 420, 3), 25, dtype=np.uint8)
            cap_frame = live_frame.copy()
            # Simulate Block Y's pixels changing in live_frame while Block X stays identical
            live_frame[115:150, 155:295] = 220

            blk_x = GameHUDBlock(id=10, original_text="Static HUD", translated_text="", bbox=BBox(120, 120, 100, 22))
            blk_y = GameHUDBlock(id=11, original_text="Late Stale Tooltip", translated_text="", bbox=BBox(260, 220, 130, 22))
            cap_patches = {
                10: extract_bbox_gray_patch(cap_frame, blk_x.bbox, offset_x=100, offset_y=100),
                11: extract_bbox_gray_patch(cap_frame, blk_y.bbox, offset_x=100, offset_y=100),
            }
            with pipe._lock:
                pipe._latest_frame = (live_frame, BBox(100, 100, 420, 240))
                pipe._active_entries = []
                sess = pipe._session_id

            pipe._run_chunked_translation_task(
                sess,
                TranslateMode.REGION,
                1.0,
                cfg,
                [[blk_x, blk_y]],
                cap_patches,
                {10: None, 11: None},
                [],
            )
            QCoreApplication.processEvents()
            # Only stationary Block X is displayed (Block Y is NOT drawn as ghost)
            self.assertEqual([b.translated_text for b in emitted_blocks[-1]], ["HUD Cố Định"])
            # Yet Block Y's translation WAS persisted to BOTH RAM & SQLite cache (0 wasted tokens!)
            self.assertEqual(pipe._hud_cache.get(SourceLang.EN, "Late Stale Tooltip"), "Bóng Ma Trễ")
            self.assertEqual(temp_cache.get(SourceLang.EN, "game_ui", "Late Stale Tooltip"), "Bóng Ma Trễ")

            pipe.shutdown()
            temp_cache.close()

    def test_09_quota_fuzzy_cache_inflight_dedup_debounce_and_batching(self) -> None:
        # 1) Fuzzy cache (>= 90% for strings >= 8 chars) absorbs 1-char OCR jitter with 0 API calls
        hud_cache = ShortTermHUDCache()
        hud_cache.set(SourceLang.EN, "Suspiciously Light Tattered Boots", "Ủng Rách Nhẹ Đáng Ngờ")
        self.assertEqual(
            hud_cache.get(SourceLang.EN, "Suspiciously Light Tattered Boot5"),
            "Ủng Rách Nhẹ Đáng Ngờ",
        )
        # Short strings (< 8 chars) must NOT fuzzy match wildly
        hud_cache.set(SourceLang.EN, "Study", "Nghiên cứu")
        self.assertIsNone(hud_cache.get(SourceLang.EN, "Studz"))

        # 2) Debounce holds brand-new uncached text on 1st tick, sends 1 single batch on 2nd tick,
        #    and In-Flight Dedup blocks duplicate submissions while API is pending!
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = CacheManager(db_path=Path(tmpdir) / "quota_test.db")
            cfg = AppConfig(source_lang=SourceLang.EN, provider="free_fallback", app_mode="game")
            frame = np.full((240, 420, 3), 20, dtype=np.uint8)

            mock_capturer = MagicMock()
            mock_capturer.get_primary_monitor_bbox.return_value = BBox(0, 0, 1920, 1080)
            mock_capturer.capture_region.return_value = frame
            mock_capturer.capture_fullscreen.return_value = (frame, BBox(0, 0, 420, 240))

            mock_ocr = MagicMock()
            mock_ocr.recognize.return_value = [
                OCRLine("Study", BBox(120, 120, 60, 22), 0.96),
                OCRLine("Transfer", BBox(120, 160, 80, 22), 0.96),
            ]

            api_calls: list[list[str]] = []
            release_api = threading.Event()

            def controlled_translate(blks, _lang):
                api_calls.append([b.text for b in blks])
                release_api.wait(timeout=1.5)
                return [
                    TranslatedBlock(
                        id=b.id,
                        original_text=b.text,
                        translated_text={"Study": "Nghiên cứu", "Transfer": "Chuyển"}[b.text],
                        bbox=b.bbox,
                        bg_color=b.bg_color,
                        fg_color=b.fg_color,
                    )
                    for b in blks
                ]

            mock_translator = MagicMock()
            mock_translator.cache = temp_cache
            mock_translator.translate_blocks.side_effect = controlled_translate

            pipe = GameTranslationPipeline(
                config=cfg,
                capturer=mock_capturer,
                ocr_engine=mock_ocr,
                translator=mock_translator,
                cache=temp_cache,
                poll_interval_sec=0.04,
                ocr_interval_sec=0.08,
                api_debounce_sec=0.18,
            )

            from concurrent.futures import ThreadPoolExecutor
            from strategies.game_mode.pipeline import _GameWorkJob

            pipe._translate_executor = ThreadPoolExecutor(max_workers=2)
            with pipe._lock:
                pipe._mode = TranslateMode.REGION
                pipe._paused = False
                pipe._session_id = 1
                sess = pipe._session_id

            job = _GameWorkJob(
                session_id=sess,
                mode=TranslateMode.REGION,
                region_logical=(100, 100, 420, 240),
                screen_origin_logical=(0, 0),
                dpr=1.0,
                config=cfg,
                force_scan=False,
            )

            try:
                # Tick 1: brand-new uncached text -> held by debounce -> 0 API calls!
                pipe._process_game_job(job)
                time.sleep(0.05)
                self.assertEqual(len(api_calls), 0, "1st tick must be held by debounce (0 API calls)")

                # Tick 2: text stabilized -> sent as 1 SINGLE BATCH for both blocks!
                pipe._process_game_job(job)
                deadline = time.monotonic() + 1.0
                while len(api_calls) < 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(len(api_calls), 1)
                self.assertEqual(sorted(api_calls[0]), ["Study", "Transfer"])

                # Tick 3 while API is STILL in-flight -> In-Flight Dedup MUST block duplicate API call!
                pipe._process_game_job(job)
                time.sleep(0.05)
                self.assertEqual(len(api_calls), 1, "In-flight dedup must prevent duplicate API calls!")
            finally:
                release_api.set()
                pipe.shutdown()
                temp_cache.close()

    def test_10_button_filter_real_words_headings_and_short_noise_filter(self) -> None:
        self.assertGreaterEqual(GAME_FULLSCREEN_MAX_OCR_WIDTH, 1600)

        # Meaningful words & ALL-CAPS game headings MUST NEVER be blocked as button icons
        must_translate = [
            OCRLine("Study", BBox(200, 100, 60, 22), 0.95),
            OCRLine("Transfer", BBox(200, 130, 80, 22), 0.95),
            OCRLine("Destroy (Hold)", BBox(200, 160, 130, 22), 0.95),
            OCRLine("Take All", BBox(200, 190, 80, 22), 0.95),
            OCRLine("ALREADY UNLOCKED", BBox(200, 220, 180, 22), 0.95),
            OCRLine("SUSPICIOUSLY LIGHT TATTERED BOOTS", BBox(200, 250, 320, 22), 0.95),
            OCRLine("COSINESS", BBox(200, 280, 95, 22), 0.95),
        ]
        for ln in must_translate:
            self.assertFalse(
                is_gamepad_or_button_icon(ln),
                f"Real game text must NOT be blocked: {ln.text!r}",
            )

        # Standalone keycaps MUST still be blocked
        for keycap in ("R", "X", "B", "LT", "RT", "CTRL"):
            self.assertTrue(
                is_gamepad_or_button_icon(OCRLine(keycap, BBox(150, 100, 28, 22), 0.97)),
                f"Standalone keycap must be blocked: {keycap!r}",
            )

        # Low-confidence (<= 3 chars, conf < 0.72) hotbar noise like "Thu" MUST be dropped
        noisy = [
            OCRLine("Thu", BBox(500, 950, 28, 16), 0.68),   # drop (len=3, conf<0.72)
            OCRLine("99", BBox(540, 950, 22, 16), 0.66),    # drop (len=2, conf<0.72)
            OCRLine("Aim", BBox(500, 500, 45, 22), 0.92),   # keep (conf>=0.72)
            OCRLine("Study", BBox(500, 540, 60, 22), 0.69), # keep (len=5 > 3)
        ]
        cleaned = filter_game_short_noise_lines(noisy)
        self.assertEqual([ln.text for ln in cleaned], ["Aim", "Study"])

    def test_11_transparent_hud_survives_3d_camera_rotation_and_solid_bg_evicts(self) -> None:
        # 1) Build synthetic frame: left half = noisy 3D forest texture (high variance -> transparent_hud);
        #    right half = uniform dark tooltip panel (low variance -> solid_bg)
        rng = np.random.default_rng(42)
        frame = rng.integers(30, 225, size=(240, 480, 3), dtype=np.uint8)
        frame[40:200, 260:460] = (32, 24, 20)  # Uniform solid dark panel on right

        hud_bbox = BBox(40, 100, 110, 24)
        tooltip_bbox = BBox(280, 100, 140, 24)

        hud_type, hud_std = classify_block_background(frame, hud_bbox)
        tip_type, tip_std = classify_block_background(frame, tooltip_bbox)
        self.assertEqual(hud_type, "transparent_hud", f"Expected transparent_hud, got {hud_type} (std={hud_std})")
        self.assertEqual(tip_type, "solid_bg", f"Expected solid_bg, got {tip_type} (std={tip_std})")

        # 2) In 60ms watcher eviction: rotating 3D camera changes EVERYTHING in frame strongly,
        #    yet transparent_hud MUST SURVIVE while closed solid_bg tooltip is evicted immediately!
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = CacheManager(db_path=Path(tmpdir) / "hud_stab.db")
            cfg = AppConfig(source_lang=SourceLang.EN, provider="free_fallback", app_mode="game")
            pipe = GameTranslationPipeline(config=cfg, cache=temp_cache, api_debounce_sec=0.0)
            emitted: list[list[GameHUDBlock]] = []
            pipe.blocks_ready.connect(lambda blks, _d: emitted.append(list(blks)), Qt.ConnectionType.DirectConnection)

            hud_blk = GameHUDBlock(
                id=0, original_text="Dodge", translated_text="Né", bbox=hud_bbox, bg_type="transparent_hud"
            )
            tip_blk = GameHUDBlock(
                id=1, original_text="Iron Sword", translated_text="Kiếm Sắt", bbox=tooltip_bbox, bg_type="solid_bg"
            )

            from strategies.game_mode.pipeline import _ActiveEntry
            with pipe._lock:
                pipe._mode = TranslateMode.FULLSCREEN
                pipe._paused = False
                pipe._session_id = 1
                pipe._active_entries = [
                    _ActiveEntry(block=hud_blk, gray_patch=extract_bbox_gray_patch(frame, hud_bbox)),
                    _ActiveEntry(block=tip_blk, gray_patch=extract_bbox_gray_patch(frame, tooltip_bbox)),
                ]

            # Rotate camera dramatically (bright sky replaces BOTH 3D bg AND closed tooltip)
            rotated_frame = np.full((240, 480, 3), 240, dtype=np.uint8)
            evicted = pipe._evict_ghost_blocks_from_frame(rotated_frame, BBox(0, 0, 480, 240), cur_session=1, dpr=1.0)
            self.assertTrue(evicted)
            # Only solid_bg tooltip evicted; transparent_hud ("Né") MUST survive!
            self.assertEqual([b.translated_text for b in emitted[-1]], ["Né"])

            # 3) Verify +-15px OCR drift hard-locks exact original bbox & font_px for transparent_hud
            stab = HUDStabilizer()
            anchored_hud = GameHUDBlock(
                id=0, original_text="Dodge Roll", translated_text="Né Đòn",
                bbox=BBox(100, 500, 120, 24), bg_type="transparent_hud", locked_font_px=20,
            )
            stab.commit([anchored_hud])
            drifted_hud = GameHUDBlock(
                id=0, original_text="Dodge Rol", translated_text="",
                bbox=BBox(115, 512, 122, 25), bg_type="transparent_hud",
            )
            matched, needs_tr, unchanged = stab.match_previous([drifted_hud])
            self.assertTrue(unchanged)
            self.assertEqual(needs_tr, [])
            self.assertEqual(matched[0].bbox, anchored_hud.bbox, "transparent_hud bbox MUST stay hard-locked!")
            self.assertEqual(matched[0].locked_font_px, 20)

            # 4) Verify 4-consecutive-missed-OCR-tick / 1.8s miss grace TTL for transparent_hud
            from strategies.game_mode.pipeline import _GameWorkJob
            mock_capturer = MagicMock()
            mock_capturer.capture_fullscreen.return_value = (rotated_frame, BBox(0, 0, 480, 240))
            mock_ocr = MagicMock()
            mock_ocr.recognize.return_value = []  # OCR misses the 3D HUD temporarily
            pipe._capturer = mock_capturer
            pipe._ocr = mock_ocr

            job = _GameWorkJob(
                session_id=1, mode=TranslateMode.FULLSCREEN, region_logical=None,
                screen_origin_logical=(0, 0), dpr=1.0, config=cfg, force_scan=False,
            )
            cleared = [0]
            pipe.clear_requested.connect(lambda: cleared.__setitem__(0, cleared[0] + 1), Qt.ConnectionType.DirectConnection)

            # Missed OCR ticks 1, 2, 3 -> transparent_hud MUST STILL stay alive (zero flicker!)
            for miss_idx in range(1, 4):
                pipe._process_game_job(job)
                self.assertEqual([b.translated_text for b in emitted[-1]], ["Né"], f"Must stay alive at miss #{miss_idx}")
                self.assertEqual(cleared[0], 0)

            # Missed OCR tick 4 -> now removed cleanly
            pipe._process_game_job(job)
            self.assertEqual(cleared[0], 1)

            pipe.shutdown()
            temp_cache.close()

    def test_12_in_flight_never_stuck_on_error_and_chunked_progressive_delivery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = CacheManager(db_path=Path(tmpdir) / "chunk_test.db")
            cfg = AppConfig(source_lang=SourceLang.EN, provider="free_fallback", app_mode="game")

            # 1) Verify _in_flight_texts is ALWAYS freed when translator raises an error
            failing_tr = MagicMock()
            failing_tr.cache = temp_cache
            failing_tr.translate_blocks.side_effect = RuntimeError("Simulated API timeout")

            pipe = GameTranslationPipeline(
                config=cfg, translator=failing_tr, cache=temp_cache, chunk_size=6, api_debounce_sec=0.0
            )
            with pipe._lock:
                pipe._mode = TranslateMode.FULLSCREEN
                pipe._paused = False
                pipe._session_id = 1
                pipe._in_flight_texts[("en", "healing potion")] = time.monotonic()

            blk = GameHUDBlock(id=0, original_text="Healing Potion", translated_text="", bbox=BBox(100, 100, 120, 22))
            pipe._run_chunked_translation_task(
                1, TranslateMode.FULLSCREEN, 1.0, cfg, [[blk]], {0: None}, {0: None}, [("en", "healing potion")]
            )
            with pipe._lock:
                self.assertNotIn(
                    ("en", "healing potion"),
                    pipe._in_flight_texts,
                    "In-flight key MUST be released in finally even on translator exception!",
                )

            # 2) Verify 14 blocks are chunked (<= 6 per chunk -> 3 chunks) and delivered progressively
            chunk_sizes_seen: list[int] = []
            emitted_counts: list[int] = []

            def chunked_translate(blks, _lang):
                chunk_sizes_seen.append(len(blks))
                return [
                    TranslatedBlock(
                        id=b.id, original_text=b.text, translated_text=f"Dịch_{b.id}",
                        bbox=b.bbox, bg_color=b.bg_color, fg_color=b.fg_color,
                    )
                    for b in blks
                ]

            failing_tr.translate_blocks.side_effect = chunked_translate
            pipe.blocks_ready.connect(
                lambda blks, _d: emitted_counts.append(len(blks)),
                Qt.ConnectionType.DirectConnection,
            )

            fourteen_blocks = [
                GameHUDBlock(
                    id=i, original_text=f"Journal Item {i}", translated_text="",
                    bbox=BBox(100, 50 + i * 32, 180, 22), bg_type="solid_bg",
                )
                for i in range(14)
            ]
            from strategies.game_mode.pipeline import _prioritize_and_chunk_blocks
            chunks = _prioritize_and_chunk_blocks(fourteen_blocks, cursor_pos=(150, 80), chunk_size=6)
            self.assertEqual([len(c) for c in chunks], [6, 6, 2])

            pipe._run_chunked_translation_task(
                1, TranslateMode.FULLSCREEN, 1.0, cfg, chunks,
                {b.id: None for b in fourteen_blocks}, {b.id: None for b in fourteen_blocks}, [],
            )
            self.assertEqual(chunk_sizes_seen, [6, 6, 2])
            self.assertEqual(emitted_counts, [6, 12, 14], "Overlay must update progressively after each chunk!")

            pipe.shutdown()
            temp_cache.close()

    def test_13_snapshot_alt_q_and_esc_tab_dismiss(self) -> None:
        self.assertEqual(dict(KEYBOARD_HOTKEY_COMBOS).get("alt+q"), "snapshot")
        self.assertGreaterEqual(GAME_SNAPSHOT_MAX_OCR_WIDTH, 1920)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = ConfigManager(Path(tmpdir) / "config.json")
            tmp_db = Path(tmpdir) / "snap_cache.db"
            frame = np.full((300, 500, 3), 24, dtype=np.uint8)

            with patch.object(cache_manager_mod, "DEFAULT_CACHE_DB_PATH", tmp_db):
                controller = main_mod.LumenTransApp(config_manager=tmp_cfg)
                controller._on_app_mode_changed("game")
                self.assertEqual(controller.config.app_mode, "game")
                # Auto-scan is IDLE (0 CPU/quota)
                self.assertEqual(controller.game_pipeline.mode, TranslateMode.IDLE)

                mock_cap = MagicMock()
                mock_cap.capture_fullscreen.return_value = (frame, BBox(0, 0, 500, 300))
                mock_ocr = MagicMock()
                mock_ocr.recognize.return_value = [
                    OCRLine("Ancient Journal Entry", BBox(100, 100, 220, 22), 0.96),
                ]
                mock_tr = MagicMock()
                mock_tr.cache = controller.game_pipeline._cache
                mock_tr.translate_blocks.return_value = [
                    TranslatedBlock(
                        id=0, original_text="Ancient Journal Entry", translated_text="Nhật ký cổ đại",
                        bbox=BBox(100, 100, 220, 22),
                    )
                ]
                controller.game_pipeline._capturer = mock_cap
                controller.game_pipeline._ocr = mock_ocr
                controller.game_pipeline._translator = mock_tr
                controller.game_pipeline._owns_translator = False

                # Press Alt+Q -> triggers snapshot even while Auto-Scan is IDLE!
                controller.hotkey_manager._dispatch_on_main_thread("snapshot")
                deadline = time.monotonic() + 1.5
                while len(controller.game_overlay.prepared_lines) == 0 and time.monotonic() < deadline:
                    QCoreApplication.processEvents()
                    time.sleep(0.01)

                self.assertTrue(controller.game_pipeline.is_snapshot_pinned)
                self.assertEqual(len(controller.game_overlay.prepared_lines), 1)
                self.assertEqual(controller.game_overlay.prepared_lines[0].text, "Nhật ký cổ đại")

                # Press Esc/Tab (snapshot_dismiss) -> dismisses & clears overlay immediately!
                controller.hotkey_manager._dispatch_on_main_thread("snapshot_dismiss")
                QCoreApplication.processEvents()
                self.assertFalse(controller.game_pipeline.is_snapshot_pinned)
                self.assertEqual(len(controller.game_overlay.prepared_lines), 0)

                controller.game_pipeline._owns_translator = True
                controller.shutdown_and_quit()
                QCoreApplication.processEvents()

    def test_14_detect_panel_bounds_and_zero_overflow_in_item_box(self) -> None:
        # Bright game world (RGB 200, 205, 210) with a dark item info panel at x=200..440, y=100..260
        img_bgr = np.full((400, 700, 3), (210, 205, 200), dtype=np.uint8)
        panel_bg_rgb = (22, 26, 34)
        img_bgr[100:260, 200:440] = (34, 26, 22)  # BGR

        # Text sits inside panel at x=216..420, y=120..190
        text_bbox = BBox(216, 120, 204, 70)
        detected = detect_panel_bounds(img_bgr, text_bbox, panel_bg_rgb)
        self.assertIsNotNone(detected)
        assert detected is not None
        self.assertLessEqual(abs(detected.x - 200), 4)
        self.assertLessEqual(abs(detected.x2 - 440), 4)
        self.assertLessEqual(abs(detected.y - 100), 4)
        self.assertLessEqual(abs(detected.y2 - 260), 4)

        # Verify GameOverlayCanvas hard-locks a very long Vietnamese item description strictly inside panel (-4px margin)
        # and shrinks font flexibly down to >= 60% without EVER overflowing panel right/left/bottom edges!
        long_vi = (
            "Đôi ủng rách nhẹ đến đáng ngờ giúp giảm 35% thể lực tiêu hao khi né đòn và tăng tốc độ "
            "di chuyển đáng kể trong những khu vực đầm lầy tối tăm."
        )
        block = GameHUDBlock(
            id=0,
            original_text="Suspiciously light tattered boots...",
            translated_text=long_vi,
            bbox=text_bbox,
            bg_color=panel_bg_rgb,
            fg_color=(248, 250, 252),
            align="left",
            expand_dir="none",
            is_paragraph=True,
            line_count=3,
            avg_line_height=20,
            bg_type="solid_bg",
            panel_bounds=detected,
        )

        canvas = GameOverlayCanvas()
        canvas.set_blocks([block], dpr=1.0)
        self.assertEqual(len(canvas.prepared_lines), 1)
        prep = canvas.prepared_lines[0]
        self.assertGreaterEqual(prep.core_rect.left(), detected.x + 6)
        self.assertLessEqual(prep.core_rect.left() + prep.core_rect.width(), detected.x2 - 6)
        self.assertLessEqual(prep.core_rect.top() + prep.core_rect.height(), detected.y2 - 6)
        # Font size within 55%..100% of base target (min 10px)
        self.assertGreaterEqual(prep.font_px, max(10, int(round(int(round(20 * 0.82)) * 0.55))))
        self.assertTrue(prep.clip_strict)
        canvas.close()

    def test_15_vertical_item_list_never_merged_as_paragraph(self) -> None:
        # Simulate Journal screen:
        # Left column: tightly-spaced vertical item list on dark panel ("Ash Sapling", "Ash Tree", "Cabbage", "Cabbage Seeds", "Potato")
        # Right column: genuine multi-line prose description (>= 5 words, >= 260px, prose punctuation)
        frame = BBox(0, 0, 1920, 1080)
        img_bgr = np.full((1080, 1920, 3), (30, 24, 20), dtype=np.uint8)

        item_rows = [
            ("Ash Sapling", BBox(120, 140, 115, 22)),
            ("Ash Tree", BBox(120, 170, 95, 22)),
            ("Cabbage", BBox(120, 200, 88, 22)),
            ("Cabbage Seeds", BBox(120, 230, 138, 22)),
            ("Potato", BBox(120, 260, 72, 22)),
        ]
        prose_rows = [
            ("This sturdy sapling grows rapidly in temperate soil,", BBox(520, 140, 410, 22)),
            ("yielding high quality timber used for crafting weapons", BBox(522, 168, 418, 22)),
            ("and reinforcing wooden fortifications against raids.", BBox(519, 196, 390, 22)),
        ]

        ocr_lines = [OCRLine(t, b, 0.96) for t, b in (item_rows + prose_rows)]
        groups, _buttons = merge_hud_lines(
            ocr_lines, SourceLang.EN, frame_bbox=frame, image_bgr=img_bgr, offset_x=0, offset_y=0
        )

        # Left list MUST stay 5 independent single-line blocks at their exact original Y!
        left_groups = sorted([g for g in groups if g.block.bbox.x < 400], key=lambda g: g.block.bbox.y)
        self.assertEqual(len(left_groups), 5, f"List items must NEVER merge into a paragraph: {[g.block.text for g in left_groups]}")
        for (exp_text, exp_bbox), grp in zip(item_rows, left_groups):
            self.assertFalse(grp.is_paragraph, f"List item {exp_text!r} must have is_paragraph=False")
            self.assertEqual(grp.block.text, exp_text)
            self.assertEqual(grp.block.bbox.y, exp_bbox.y)
            self.assertEqual(grp.block.bbox.h, exp_bbox.h)

        # Right prose description MUST merge into 1 single paragraph block!
        right_groups = [g for g in groups if g.block.bbox.x >= 400]
        self.assertEqual(len(right_groups), 1)
        self.assertTrue(right_groups[0].is_paragraph)
        self.assertEqual(right_groups[0].block.line_count, 3)

    def test_16_long_vietnamese_paragraph_and_panel_list_strictly_inside_safe_rect(self) -> None:
        from PyQt6.QtCore import QRectF
        from PyQt6.QtGui import QFont, QFontMetricsF

        # 1) Long Vietnamese paragraph (> 1.4x English length) WITHOUT panel_bounds (gradient/textured box fallback)
        #    MUST still shrink font and fit 100% inside safe_rect (both width AND height)!
        orig_bbox = BBox(520, 140, 280, 74)
        long_vi = (
            "Cây non cứng cáp này sinh trưởng cực nhanh trên vùng đất ôn đới phì nhiêu, mang lại "
            "nguồn gỗ chất lượng cao dùng để chế tạo vũ khí và gia cố công trình phòng thủ."
        )
        para_blk = GameHUDBlock(
            id=0,
            original_text="This sturdy sapling grows rapidly in temperate soil and yields quality wood.",
            translated_text=long_vi,
            bbox=orig_bbox,
            bg_color=(24, 28, 36),
            fg_color=(248, 250, 252),
            align="left",
            expand_dir="none",
            is_paragraph=True,
            line_count=3,
            avg_line_height=20,
            bg_type="solid_bg",
            panel_bounds=None,  # tests gradient/textured fallback max_width cap (<= 1.12x)
        )

        # 2) Single-line item in left column (x=120..220) with right column starting at x=280 -> MUST NEVER cross x=272!
        list_blk = GameHUDBlock(
            id=1,
            original_text="Cabbage Seeds",
            translated_text="Hạt giống bắp cải mùa đông siêu phẩm hiếm có",
            bbox=BBox(120, 140, 100, 22),
            bg_color=(24, 28, 36),
            fg_color=(248, 250, 252),
            align="left",
            expand_dir="right",
            is_paragraph=False,
            bg_type="solid_bg",
            panel_bounds=BBox(100, 100, 320, 300),
        )
        right_col_blk = GameHUDBlock(
            id=2,
            original_text="x12",
            translated_text="x12",
            bbox=BBox(280, 140, 36, 22),
            bg_color=(24, 28, 36),
            fg_color=(248, 250, 252),
            align="left",
            expand_dir="right",
            is_paragraph=False,
            bg_type="solid_bg",
            panel_bounds=BBox(100, 100, 320, 300),
        )

        canvas = GameOverlayCanvas()
        canvas.set_blocks([para_blk, list_blk, right_col_blk], dpr=1.0)
        self.assertEqual(len(canvas.prepared_lines), 3)

        # Check paragraph: width capped at <= 1.12x + padding, and measured text fits strictly inside safe_rect
        prep_para = canvas.prepared_lines[0]
        self.assertTrue(prep_para.clip_strict)
        self.assertLessEqual(prep_para.safe_rect.width(), int(round(orig_bbox.w * 1.12)) + 12)
        font = QFont("Segoe UI")
        font.setWeight(QFont.Weight.DemiBold)
        font.setPixelSize(prep_para.font_px)
        fm = QFontMetricsF(font)
        br = fm.boundingRect(
            QRectF(0.0, 0.0, float(prep_para.text_rect.width()), 100_000.0),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            prep_para.text,
        )
        self.assertLessEqual(float(br.width()), float(prep_para.safe_rect.width()) + 1.5)
        self.assertLessEqual(float(br.height()), float(prep_para.safe_rect.height()) + 2.0)

        # Check list item: strictly clipped before right column (x <= 280 - 8 = 272) and fits/elides cleanly
        prep_list = canvas.prepared_lines[1]
        self.assertTrue(prep_list.clip_strict)
        self.assertLessEqual(prep_list.core_rect.left() + prep_list.core_rect.width(), 280 - 8 + 1)
        self.assertGreaterEqual(prep_list.font_px, 10)
        canvas.close()


if __name__ == "__main__":
    unittest.main()
