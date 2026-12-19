from __future__ import annotations

import os
from pathlib import Path
import py_compile
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import requests

# Ensure project root is on sys.path when invoked from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtCore import QCoreApplication, QRect, QRectF, Qt
from PyQt6.QtGui import QFont, QFontMetricsF
from PyQt6.QtWidgets import QApplication

import cache_manager as cache_manager_mod
from cache_manager import CacheManager
from capture import has_frame_changed
from color_sampler import contrast_ratio, enrich_blocks_with_colors, sample_block_colors
from config_manager import ConfigManager
from floating_ball import FloatingBall
from hotkey_manager import HotkeyManager, KEYBOARD_HOTKEY_COMBOS
import main as main_mod
from models import AppConfig, BBox, OCRLine, SourceLang, TextBlock, TranslateMode, TranslatedBlock
from ocr_engine import OCREngine, filter_ocr_lines, is_url_or_noise_text
from overlay_canvas import OverlayCanvas
from pipeline import (
    CLOUD_MIN_REQUEST_INTERVAL_SECONDS,
    REGION_OCR_INTERVAL_SECONDS,
    TranslationPipeline,
    compute_text_similarity,
    normalize_ocr_blocks_signature,
)
from prompts import build_system_prompt, build_user_payload
from region_selector import RegionSelector
from settings_dialog import SettingsDialog
from text_merger import merge_ocr_lines
from translator import (
    LOCAL_OLLAMA_TIMEOUT_SECONDS,
    MIN_CLOUD_INTERVAL_SECONDS,
    OVERLOAD_COOLDOWN_SECONDS,
    REGION_MIN_CLOUD_INTERVAL_SECONDS,
    REQUEST_TIMEOUT_SECONDS,
    SmartTranslator,
    parse_llm_translations,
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
    _APP = QApplication(["lumentrans-smoke-test"])
    _APP.setQuitOnLastWindowClosed(False)
    return _APP


def _load_windows_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in candidates:
        path = fonts_dir / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    raise RuntimeError(f"None of the required Windows fonts were found: {candidates}")


def _render_text_image_bgr(
    lines: list[tuple[str, tuple[int, int]]],
    font_candidates: tuple[str, ...],
    font_size: int = 36,
    size: tuple[int, int] = (720, 220),
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
    fg_rgb: tuple[int, int, int] = (15, 15, 15),
) -> np.ndarray:
    img = Image.new("RGB", size, color=bg_rgb)
    draw = ImageDraw.Draw(img)
    font = _load_windows_font(font_candidates, font_size)
    for text, pos in lines:
        draw.text(pos, text, fill=fg_rgb, font=font)
    rgb = np.asarray(img, dtype=np.uint8)
    # Convert RGB -> BGR contiguous uint8 for OpenCV / RapidOCR.
    return np.ascontiguousarray(rgb[:, :, ::-1])


class TestLumenTransSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _ensure_qapp()
        cls.ocr_engine = OCREngine()

    def test_01_py_compile_all_python_files(self) -> None:
        py_files = sorted(PROJECT_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 15)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)

    def test_02_frame_diff_detection(self) -> None:
        frame_a = np.full((180, 320, 3), 240, dtype=np.uint8)
        frame_b = frame_a.copy()
        frame_c = frame_a.copy()
        frame_c[40:140, 60:260] = 20

        changed_none, mad_none = has_frame_changed(None, frame_a)
        self.assertTrue(changed_none)
        self.assertEqual(mad_none, 255.0)

        changed_same, mad_same = has_frame_changed(frame_a, frame_b, threshold=4.0)
        self.assertFalse(changed_same)
        self.assertLess(mad_same, 0.01)

        changed_diff, mad_diff = has_frame_changed(frame_a, frame_c, threshold=4.0)
        self.assertTrue(changed_diff)
        self.assertGreater(mad_diff, 4.0)

    def test_03_ocr_english_and_chinese_synthetic_images(self) -> None:
        # 1) English synthetic image
        en_img = _render_text_image_bgr(
            lines=[("Hello LumenTrans World", (40, 45)), ("Screen Translation Ready", (40, 115))],
            font_candidates=("arial.ttf", "segoeui.ttf"),
            font_size=36,
            size=(760, 220),
        )
        en_lines = self.ocr_engine.recognize(
            en_img,
            SourceLang.EN,
            offset_x=100,
            offset_y=200,
            min_confidence=0.5,
        )
        self.assertGreaterEqual(len(en_lines), 1, "OCR should detect English text")
        joined_en = " ".join(ln.text for ln in en_lines).lower()
        self.assertTrue(
            ("hello" in joined_en) or ("lumen" in joined_en) or ("translation" in joined_en),
            f"Unexpected EN OCR output: {joined_en!r}",
        )
        for ln in en_lines:
            self.assertIsInstance(ln.bbox, BBox)
            self.assertGreater(ln.bbox.w, 10)
            self.assertGreater(ln.bbox.h, 8)
            self.assertGreaterEqual(ln.bbox.x, 100)
            self.assertGreaterEqual(ln.bbox.y, 200)
            self.assertLessEqual(ln.bbox.x2, 100 + en_img.shape[1] + 5)
            self.assertLessEqual(ln.bbox.y2, 200 + en_img.shape[0] + 5)

        # 2) Chinese synthetic image
        zh_img = _render_text_image_bgr(
            lines=[("你好世界欢迎使用", (50, 45)), ("屏幕实时翻译工具", (50, 120))],
            font_candidates=("msyh.ttc", "simsun.ttc", "simhei.ttf"),
            font_size=40,
            size=(760, 220),
        )
        zh_lines = self.ocr_engine.recognize(
            zh_img,
            SourceLang.ZH,
            offset_x=50,
            offset_y=80,
            min_confidence=0.5,
        )
        self.assertGreaterEqual(len(zh_lines), 1, "OCR should detect Chinese text")
        joined_zh = "".join(ln.text for ln in zh_lines)
        self.assertTrue(
            any(ch in joined_zh for ch in ("你", "好", "世", "界", "屏", "幕", "翻", "译")),
            f"Unexpected ZH OCR output: {joined_zh!r}",
        )
        for ln in zh_lines:
            self.assertIsInstance(ln.bbox, BBox)
            self.assertGreater(ln.bbox.w, 10)
            self.assertGreater(ln.bbox.h, 8)
            self.assertGreaterEqual(ln.bbox.x, 50)
            self.assertGreaterEqual(ln.bbox.y, 80)
            self.assertLessEqual(ln.bbox.x2, 50 + zh_img.shape[1] + 5)
            self.assertLessEqual(ln.bbox.y2, 80 + zh_img.shape[0] + 5)

    def test_04_text_merger_multiline_and_columns(self) -> None:
        # Left column: 2-line paragraph + Right column: 2-line paragraph separated horizontally
        lines = [
            OCRLine(text="第一行中文内容", bbox=BBox(20, 40, 200, 24), confidence=0.95),
            OCRLine(text="第二行继续说明", bbox=BBox(20, 72, 205, 24), confidence=0.94),
            OCRLine(text="右侧栏第一行", bbox=BBox(420, 40, 190, 24), confidence=0.96),
            OCRLine(text="右侧栏第二行", bbox=BBox(420, 72, 195, 24), confidence=0.93),
        ]
        blocks = merge_ocr_lines(lines, SourceLang.ZH)
        self.assertEqual(len(blocks), 2, f"Expected 2 separate columns, got {len(blocks)}: {blocks}")

        blocks_by_x = sorted(blocks, key=lambda b: b.bbox.x)
        self.assertEqual(blocks_by_x[0].text, "第一行中文内容第二行继续说明")
        self.assertEqual(blocks_by_x[0].line_count, 2)
        self.assertEqual(blocks_by_x[0].bbox, BBox(20, 40, 205, 56))

        self.assertEqual(blocks_by_x[1].text, "右侧栏第一行右侧栏第二行")
        self.assertEqual(blocks_by_x[1].line_count, 2)
        self.assertEqual(blocks_by_x[1].bbox, BBox(420, 40, 195, 56))

        # English hyphenation and space joining
        en_lines = [
            OCRLine(text="Real-time trans-", bbox=BBox(10, 10, 220, 22), confidence=0.95),
            OCRLine(text="lation engine", bbox=BBox(10, 38, 190, 22), confidence=0.95),
        ]
        en_blocks = merge_ocr_lines(en_lines, SourceLang.EN)
        self.assertEqual(len(en_blocks), 1)
        self.assertEqual(en_blocks[0].text, "Real-time translation engine")

    def test_05_color_sampler_light_and_dark_backgrounds(self) -> None:
        # Light background (RGB 245, 248, 252) with dark text strokes inside bbox
        light_bgr = np.zeros((120, 260, 3), dtype=np.uint8)
        light_bgr[:, :] = (252, 248, 245)  # BGR for RGB(245, 248, 252)
        light_bgr[45:65, 60:180] = (30, 25, 20)  # Dark text strokes

        bbox_light = BBox(x=150, y=135, w=140, h=40)  # offset (100, 100) -> local (50, 35, 140, 40)
        bg_l, fg_l = sample_block_colors(light_bgr, bbox_light, offset_x=100, offset_y=100)
        self.assertLessEqual(abs(bg_l[0] - 245), 5)
        self.assertLessEqual(abs(bg_l[1] - 248), 5)
        self.assertLessEqual(abs(bg_l[2] - 252), 5)
        self.assertGreaterEqual(contrast_ratio(bg_l, fg_l), 4.5)

        # Dark background (RGB 24, 28, 36) with bright text strokes inside bbox
        dark_bgr = np.zeros((120, 260, 3), dtype=np.uint8)
        dark_bgr[:, :] = (36, 28, 24)  # BGR for RGB(24, 28, 36)
        dark_bgr[45:65, 60:180] = (240, 245, 250)  # Light text strokes

        bbox_dark = BBox(x=50, y=35, w=140, h=40)
        bg_d, fg_d = sample_block_colors(dark_bgr, bbox_dark)
        self.assertLessEqual(abs(bg_d[0] - 24), 5)
        self.assertLessEqual(abs(bg_d[1] - 28), 5)
        self.assertLessEqual(abs(bg_d[2] - 36), 5)
        self.assertGreaterEqual(contrast_ratio(bg_d, fg_d), 4.5)

        # Verify enrich_blocks_with_colors updates blocks in-place
        block = TextBlock(id=0, text="Test", bbox=bbox_dark)
        enrich_blocks_with_colors(dark_bgr, [block])
        self.assertEqual(block.bg_color, bg_d)
        self.assertEqual(block.fg_color, fg_d)

    def test_06_translator_cache_and_free_fallback(self) -> None:
        # Verify prompts & JSON parser resilience
        prompt_zh = build_system_prompt(SourceLang.ZH, "han_viet_literary")
        self.assertIn("JSON", prompt_zh)
        payload = build_user_payload([TextBlock(id=0, text="你好", bbox=BBox(0, 0, 40, 20))])
        self.assertIn('"id":0', payload)
        parsed = parse_llm_translations('```json\n{"translations":[{"id":0,"text":"Xin chào"}]}\n```', {0})
        self.assertEqual(parsed, {0: "Xin chào"})

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_cache.db"
            cfg = AppConfig(source_lang=SourceLang.ZH, provider="gemini", api_key="")
            self.assertEqual(cfg.effective_provider(), "free_fallback")
            self.assertTrue(cfg.needs_api_key_notice())

            cache = CacheManager(db_path=db_path)
            translator = SmartTranslator(cfg, cache=cache, timeout=4.0)
            blocks = [
                TextBlock(id=0, text="开始游戏", bbox=BBox(10, 10, 100, 30)),
                TextBlock(id=1, text="系统设置", bbox=BBox(10, 50, 100, 30)),
            ]

            # Mocked free fallback HTTP response: verifies free fallback batching + caching
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = [
                [["Bắt đầu trò chơi\n[[[LUMEN_SPLIT]]]\nCài đặt hệ thống", "src", None, None, 10]],
                None,
                "zh-CN",
            ]

            with patch.object(translator._session, "request", return_value=mock_resp) as mock_req:
                first_out = translator.translate_blocks(blocks, SourceLang.ZH)
                self.assertEqual(mock_req.call_count, 1)
                self.assertEqual(len(first_out), 2)
                self.assertEqual(first_out[0].translated_text, "Bắt đầu trò chơi")
                self.assertEqual(first_out[1].translated_text, "Cài đặt hệ thống")

                # Repeat call: MUST hit in-memory LRU cache in < 1ms with ZERO network calls!
                t0 = time.perf_counter()
                second_out = translator.translate_blocks(blocks, SourceLang.ZH)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                self.assertEqual(mock_req.call_count, 1, "Cache hit must trigger zero network calls")
                self.assertLess(elapsed_ms, 1.0, f"Cache hit too slow: {elapsed_ms:.3f} ms")
                self.assertEqual(second_out[0].translated_text, "Bắt đầu trò chơi")
                self.assertEqual(second_out[1].translated_text, "Cài đặt hệ thống")

                # Measure pure CacheManager.get speed directly (< 1ms)
                t_get0 = time.perf_counter()
                cached_val = cache.get(SourceLang.ZH, cfg.style_preset, "开始游戏")
                get_ms = (time.perf_counter() - t_get0) * 1000.0
                self.assertEqual(cached_val, "Bắt đầu trò chơi")
                self.assertLess(get_ms, 1.0, f"In-memory cache get took {get_ms:.3f} ms")

            cache.close()

            # Verify SQLite persistence across a fresh CacheManager instance
            cache_reloaded = CacheManager(db_path=db_path)
            self.assertEqual(
                cache_reloaded.get(SourceLang.ZH, cfg.style_preset, "开始游戏"),
                "Bắt đầu trò chơi",
            )
            cache_reloaded.close()

            # Verify mocked Gemini LLM path when API key is configured
            llm_cfg = AppConfig(source_lang=SourceLang.EN, provider="gemini", api_key="test-key")
            self.assertEqual(llm_cfg.effective_provider(), "gemini")
            self.assertFalse(llm_cfg.needs_api_key_notice())

            llm_cache = CacheManager(db_path=Path(tmpdir) / "llm_cache.db")
            llm_translator = SmartTranslator(llm_cfg, cache=llm_cache, timeout=4.0)
            gemini_resp = MagicMock()
            gemini_resp.status_code = 200
            gemini_resp.json.return_value = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '{"translations":[{"id":0,"text":"Cài đặt hệ thống"}]}'}
                            ]
                        }
                    }
                ]
            }
            with patch.object(llm_translator._session, "request", return_value=gemini_resp) as mock_gem:
                out_llm = llm_translator.translate_blocks(
                    [TextBlock(id=0, text="System Settings", bbox=BBox(0, 0, 120, 24))],
                    SourceLang.EN,
                )
                self.assertEqual(mock_gem.call_count, 1)
                self.assertEqual(out_llm[0].translated_text, "Cài đặt hệ thống")
            llm_cache.close()

            # Live free fallback probe (gracefully tolerates offline environment)
            live_cache = CacheManager(db_path=Path(tmpdir) / "live_cache.db")
            live_translator = SmartTranslator(
                AppConfig(source_lang=SourceLang.EN, provider="free_fallback"),
                cache=live_cache,
                timeout=3.0,
            )
            ok, msg = live_translator.test_connection()
            self.assertIsInstance(ok, bool)
            self.assertIsInstance(msg, str)
            self.assertTrue(len(msg) > 0)
            live_cache.close()

    def test_07_pyqt6_ui_win32_and_hotkeys(self) -> None:
        # 1) FloatingBall
        ball = FloatingBall(initial_lang=SourceLang.ZH)
        ball.set_language(SourceLang.EN)
        ball.set_status("active")
        ball.set_status("busy")
        ball.set_status("paused")
        ball.set_status("idle")
        ball.set_api_key_warning(True)
        ball.show()
        QCoreApplication.processEvents()
        ball.collapse_menu()
        ball.close_all()

        # 2) OverlayCanvas + Win32 WDA_EXCLUDEFROMCAPTURE & click-through
        overlay = OverlayCanvas()
        overlay.set_opacity(240)
        overlay.set_active_region(QRect(40, 40, 400, 200))
        overlay.set_blocks(
            [
                TranslatedBlock(
                    id=0,
                    original_text="Hello",
                    translated_text="Xin chào LumenTrans",
                    bbox=BBox(60, 60, 240, 48),
                    bg_color=(245, 248, 252),
                    fg_color=(18, 23, 34),
                )
            ],
            dpr=1.0,
        )
        overlay.show()
        QCoreApplication.processEvents()
        overlay.repaint()
        QCoreApplication.processEvents()
        if sys.platform == "win32":
            self.assertTrue(
                overlay.exclude_from_capture_ok,
                "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed on OverlayCanvas",
            )
            self.assertTrue(
                overlay.click_through_ok,
                "Win32 click-through extended style failed on OverlayCanvas",
            )
        overlay.clear_overlay(clear_region=True)
        overlay.hide()
        overlay.close()

        # 3) RegionSelector
        selector = RegionSelector()
        selector.start_selection()
        QCoreApplication.processEvents()
        if sys.platform == "win32":
            self.assertTrue(
                selector.exclude_from_capture_ok,
                "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed on RegionSelector",
            )
        selector.hide()
        selector.close()

        # 4) SettingsDialog
        cfg = AppConfig(source_lang=SourceLang.ZH, provider="gemini", api_key="")
        dlg = SettingsDialog(cfg, test_callback=lambda _c: (True, "OK"))
        built = dlg.build_config()
        self.assertEqual(built.provider, "gemini")
        self.assertEqual(built.source_lang, SourceLang.ZH)
        self.assertTrue(dlg._amber_banner.isVisible() or cfg.needs_api_key_notice())
        dlg.close()

        # 5) HotkeyManager start() + stop()
        hk = HotkeyManager()
        started = hk.start()
        self.assertTrue(started, "HotkeyManager failed to register hotkeys")
        self.assertTrue(hk.is_running)
        self.assertIn(hk.backend, ("keyboard", "pynput"))
        t0 = time.perf_counter()
        hk.stop()
        stop_sec = time.perf_counter() - t0
        self.assertFalse(hk.is_running)
        self.assertLess(stop_sec, 0.5)

    def test_08_pipeline_lifecycle_dpi_and_fast_shutdown(self) -> None:
        # Verify DPI logical -> physical conversion & clamping
        mon = BBox(0, 0, 2560, 1440)
        phys = TranslationPipeline.logical_to_physical_bbox(
            region_logical=(100, 200, 400, 300),
            dpr=1.25,
            screen_origin_logical=(0, 0),
            monitor_bbox=mon,
        )
        self.assertEqual(phys, BBox(125, 250, 500, 375))

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = CacheManager(db_path=Path(tmpdir) / "pipe_cache.db")
            cfg = AppConfig(
                source_lang=SourceLang.EN,
                provider="free_fallback",
                scan_interval_ms=200,
            )

            # Fast deterministic mocks so pipeline executes end-to-end without waiting on network
            fake_frame = np.full((120, 240, 3), 250, dtype=np.uint8)
            mock_capturer = MagicMock()
            mock_capturer.get_primary_monitor_bbox.return_value = BBox(0, 0, 1920, 1080)
            mock_capturer.capture_fullscreen.return_value = (fake_frame, BBox(0, 0, 1920, 1080))
            mock_capturer.capture_region.return_value = fake_frame

            mock_ocr = MagicMock()
            mock_ocr.recognize.return_value = [
                OCRLine(text="Hello", bbox=BBox(110, 110, 80, 24), confidence=0.98)
            ]

            mock_translator = MagicMock()
            mock_translator.cache = temp_cache
            mock_translator.translate_blocks.return_value = [
                TranslatedBlock(
                    id=0,
                    original_text="Hello",
                    translated_text="Xin chào",
                    bbox=BBox(110, 110, 80, 24),
                    bg_color=(250, 250, 250),
                    fg_color=(18, 23, 34),
                )
            ]

            pipeline = TranslationPipeline(
                config=cfg,
                capturer=mock_capturer,
                ocr_engine=mock_ocr,
                translator=mock_translator,
                cache=temp_cache,
            )

            received_blocks: list[tuple[list, float]] = []
            received_statuses: list[str] = []
            pipeline.blocks_ready.connect(
                lambda blks, dpr: received_blocks.append((blks, dpr)),
                Qt.ConnectionType.QueuedConnection,
            )
            pipeline.status_changed.connect(
                lambda st: received_statuses.append(st),
                Qt.ConnectionType.QueuedConnection,
            )

            # Start region mode
            pipeline.start_region((100, 100, 240, 120), dpr=1.0, screen_origin_logical=(0, 0))
            self.assertEqual(pipeline.mode, TranslateMode.REGION)
            self.assertTrue(pipeline.is_active)

            # Wait up to 1.0s for at least one blocks_ready emission
            deadline = time.monotonic() + 1.0
            while not received_blocks and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            self.assertGreaterEqual(len(received_blocks), 1, "Pipeline did not emit blocks_ready")
            self.assertEqual(received_blocks[0][0][0].translated_text, "Xin chào")

            # Pause -> verify paused state
            pipeline.pause()
            self.assertTrue(pipeline.is_paused)
            self.assertFalse(pipeline.is_active)

            # Resume -> verify restored REGION mode
            resumed_mode = pipeline.resume(dpr=1.0)
            self.assertEqual(resumed_mode, TranslateMode.REGION)
            self.assertTrue(pipeline.is_active)

            # Shutdown MUST complete cleanly in < 0.5s
            t_shut = time.perf_counter()
            pipeline.shutdown()
            shut_elapsed = time.perf_counter() - t_shut
            self.assertLess(
                shut_elapsed,
                0.5,
                f"TranslationPipeline.shutdown() took {shut_elapsed:.3f}s (expected < 0.5s)",
            )
            QCoreApplication.processEvents()
            self.assertIn("active", received_statuses)
            self.assertIn("paused", received_statuses)

    def test_09_main_app_run_bat_and_requirements(self) -> None:
        # Verify main.py symbols & clean controller lifecycle using temp config/cache paths
        self.assertTrue(callable(main_mod.main))
        self.assertTrue(hasattr(main_mod, "LumenTransApp"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = ConfigManager(Path(tmpdir) / "config.json")
            tmp_db = Path(tmpdir) / "translation_cache.db"
            with patch.object(cache_manager_mod, "DEFAULT_CACHE_DB_PATH", tmp_db):
                controller = main_mod.LumenTransApp(config_manager=tmp_cfg)
                controller.start()
                QCoreApplication.processEvents()

                t0 = time.perf_counter()
                controller.shutdown_and_quit()
                elapsed = time.perf_counter() - t0
                self.assertLess(elapsed, 0.5, f"LumenTransApp.shutdown_and_quit took {elapsed:.3f}s")
                QCoreApplication.processEvents()

        # Verify requirements.txt
        req_path = PROJECT_ROOT / "requirements.txt"
        self.assertTrue(req_path.exists(), "requirements.txt is missing")
        req_text = req_path.read_text(encoding="utf-8").lower()
        for pkg in (
            "pyqt6",
            "mss",
            "numpy",
            "pillow",
            "requests",
            "rapidocr",
            "onnxruntime",
            "opencv-python-headless",
            "keyboard",
        ):
            self.assertIn(pkg, req_text, f"Missing package {pkg!r} in requirements.txt")

        # Verify run.bat
        bat_path = PROJECT_ROOT / "run.bat"
        self.assertTrue(bat_path.exists(), "run.bat is missing")
        bat_text = bat_path.read_text(encoding="utf-8")
        self.assertIn('cd /d "%~dp0"', bat_text)
        self.assertIn("requirements.txt", bat_text)
        self.assertIn("main.py", bat_text)

    def test_10_key_pool_429_rotation_cooldown_and_recovery(self) -> None:
        # 1) AppConfig multi-key & Ollama local fields
        cfg = AppConfig(
            source_lang=SourceLang.EN,
            provider="gemini",
            api_key="key-alpha\nkey-beta, key-alpha\n",
            model_name="gemini-2.5-flash",
            local_ollama_url="http://localhost:11434/v1",
            local_ollama_model="qwen2.5:3b",
            use_local_mode=False,
        )
        self.assertEqual(cfg.get_api_keys(), ["key-alpha", "key-beta"])
        self.assertEqual(cfg.get_model_names(), ["gemini-2.5-flash"])
        reloaded = AppConfig.from_dict(cfg.to_dict())
        self.assertEqual(reloaded.local_ollama_url, "http://localhost:11434/v1")
        self.assertEqual(reloaded.local_ollama_model, "qwen2.5:3b")
        self.assertFalse(reloaded.use_local_mode)

        now = [1000.0]

        def fake_clock() -> float:
            return now[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            cache = CacheManager(db_path=Path(tmpdir) / "pool_cache.db")
            tr = SmartTranslator(
                cfg,
                cache=cache,
                timeout=3.0,
                cooldown_seconds=65.0,
                clock=fake_clock,
            )

            called_keys: list[str] = []
            google_calls = [0]

            def fake_request(method: str, url: str, **kwargs):
                resp = MagicMock()
                if "translate.googleapis.com" in url:
                    google_calls[0] += 1
                    resp.status_code = 200
                    resp.json.return_value = [[["Dịch Google Fallback", "src", None, None, 10]], None, "en"]
                    return resp

                key = (kwargs.get("params") or {}).get("key", "")
                called_keys.append(key)

                # First test scenario: key-alpha returns 429, key-beta returns 200
                if key == "key-alpha" and now[0] < 1065.0:
                    resp.status_code = 429
                    resp.text = '{"error":{"message":"Quota exceeded"}}'
                    resp.json.return_value = {"error": {"message": "Quota exceeded"}}
                    return resp

                if key == "key-beta" and now[0] >= 1010.0 and now[0] < 1065.0:
                    # Second scenario: both keys return 429
                    resp.status_code = 429
                    resp.text = '{"error":{"message":"Quota exceeded"}}'
                    resp.json.return_value = {"error": {"message": "Quota exceeded"}}
                    return resp

                resp.status_code = 200
                resp.json.return_value = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": '{"translations":[{"id":0,"text":"Bản dịch AI chuẩn"}]}'}
                                ]
                            }
                        }
                    ]
                }
                return resp

            with patch.object(tr._session, "request", side_effect=fake_request):
                # Call 1: key-alpha hits 429 -> must immediately jump to key-beta without Google fallback!
                out1 = tr.translate_blocks(
                    [TextBlock(id=0, text="Attack the boss", bbox=BBox(0, 0, 120, 30))],
                    SourceLang.EN,
                )
                self.assertEqual(out1[0].translated_text, "Bản dịch AI chuẩn")
                self.assertEqual(called_keys, ["key-alpha", "key-beta"])
                self.assertEqual(google_calls[0], 0, "Must NOT fall back to Google while key-beta is healthy")
                self.assertTrue(tr.is_in_cooldown("gemini", "key-alpha", "gemini-2.5-flash"))
                self.assertFalse(tr.is_in_cooldown("gemini", "key-beta", "gemini-2.5-flash"))

                # Call 2 (still within 65s): key-alpha is skipped cleanly, uses key-beta directly
                called_keys.clear()
                out2 = tr.translate_blocks(
                    [TextBlock(id=0, text="Defend the castle", bbox=BBox(0, 0, 120, 30))],
                    SourceLang.EN,
                )
                self.assertEqual(out2[0].translated_text, "Bản dịch AI chuẩn")
                self.assertEqual(called_keys, ["key-beta"])
                self.assertEqual(google_calls[0], 0)

                # Call 3: now key-beta ALSO returns 429 -> all keys cooling -> falls back to Google Translate
                now[0] = 1010.0
                called_keys.clear()
                out3 = tr.translate_blocks(
                    [TextBlock(id=0, text="Open inventory", bbox=BBox(0, 0, 120, 30))],
                    SourceLang.EN,
                )
                self.assertEqual(out3[0].translated_text, "Dịch Google Fallback")
                self.assertEqual(called_keys, ["key-beta"])
                self.assertEqual(google_calls[0], 1)
                self.assertTrue(tr.is_in_cooldown("gemini", "key-beta", "gemini-2.5-flash"))

                # Call 4: advance past 65s cooldown for key-alpha (1000 + 65 = 1065) -> auto-recovers to AI!
                now[0] = 1066.0
                called_keys.clear()
                out4 = tr.translate_blocks(
                    [TextBlock(id=0, text="Victory achieved", bbox=BBox(0, 0, 120, 30))],
                    SourceLang.EN,
                )
                self.assertEqual(out4[0].translated_text, "Bản dịch AI chuẩn")
                self.assertEqual(called_keys, ["key-alpha"])
                self.assertEqual(google_calls[0], 1, "Must recover to AI automatically once cooldown expires")

                stats = tr.get_runtime_stats()
                self.assertGreaterEqual(stats["requests_today"], 4)
                self.assertIn("Gemini", stats["source_label"])

            # Verify Ollama Local mode calls local_ollama_url with local_ollama_model
            local_cfg = AppConfig(
                source_lang=SourceLang.EN,
                provider="gemini",
                api_key="",
                local_ollama_url="http://localhost:11434/v1",
                local_ollama_model="qwen2.5:3b",
                use_local_mode=True,
            )
            self.assertEqual(local_cfg.effective_provider(), "ollama_local")
            self.assertTrue(local_cfg.is_local_effective())
            self.assertFalse(local_cfg.needs_api_key_notice())

            tr.update_config(local_cfg)
            ollama_resp = MagicMock()
            ollama_resp.status_code = 200
            ollama_resp.json.return_value = {
                "choices": [{"message": {"content": '{"translations":[{"id":0,"text":"Phụ đề phim chuẩn"}]}'}}]
            }
            with patch.object(tr._session, "request", return_value=ollama_resp) as mock_ollama:
                out_local = tr.translate_blocks(
                    [TextBlock(id=0, text="Movie subtitle line", bbox=BBox(0, 0, 120, 30))],
                    SourceLang.EN,
                )
                self.assertEqual(out_local[0].translated_text, "Phụ đề phim chuẩn")
                call_args, call_kwargs = mock_ollama.call_args
                self.assertIn("http://localhost:11434/v1/chat/completions", call_args[1])
                self.assertEqual(call_kwargs["json"]["model"], "qwen2.5:3b")
                self.assertIn("Ollama Local", tr.get_runtime_stats()["source_label"])

            cache.close()

    def test_11_pipeline_text_dedup_rate_limit_and_ui_controls(self) -> None:
        # 1) Text-Level Deduplication similarity helper (>= 0.90 skips API)
        sig1 = normalize_ocr_blocks_signature(
            [TextBlock(id=0, text="Hello world, how are you today?", bbox=BBox(0, 0, 100, 20))]
        )
        sig2 = normalize_ocr_blocks_signature(
            [TextBlock(id=0, text="Hello world, how are you today!", bbox=BBox(0, 0, 100, 20))]
        )
        sig3 = normalize_ocr_blocks_signature(
            [TextBlock(id=0, text="Completely different subtitle now", bbox=BBox(0, 0, 100, 20))]
        )
        self.assertGreaterEqual(compute_text_similarity(sig1, sig2), 0.90)
        self.assertLess(compute_text_similarity(sig1, sig3), 0.50)

        # 2) Pipeline skips translate_blocks when background changes but subtitle text similarity >= 0.90
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = CacheManager(db_path=Path(tmpdir) / "dedup_cache.db")
            cfg = AppConfig(
                source_lang=SourceLang.EN,
                provider="gemini",
                api_key="k1",
                scan_interval_ms=150,
                use_local_mode=True,
            )

            frame_seq = [
                np.full((100, 200, 3), 240, dtype=np.uint8),
                np.full((100, 200, 3), 20, dtype=np.uint8),   # Dramatic movie background change
                np.full((100, 200, 3), 20, dtype=np.uint8),   # Stabilized debounce frame
            ]
            frame_idx = [0]

            def next_frame():
                i = min(frame_idx[0], len(frame_seq) - 1)
                frame_idx[0] += 1
                return (frame_seq[i], BBox(0, 0, 200, 100))

            mock_capturer = MagicMock()
            mock_capturer.capture_fullscreen.side_effect = next_frame

            ocr_calls = [0]

            def fake_ocr(_img, _lang, offset_x=0, offset_y=0):
                ocr_calls[0] += 1
                # Slight OCR punctuation flicker ("." vs "!") -> >= 0.90 similarity
                txt = "We must defend the gate." if ocr_calls[0] == 1 else "We must defend the gate!"
                return [OCRLine(text=txt, bbox=BBox(10, 10, 180, 24), confidence=0.95)]

            mock_ocr = MagicMock()
            mock_ocr.recognize.side_effect = fake_ocr

            mock_translator = MagicMock()
            mock_translator.cache = temp_cache
            mock_translator.has_uncached_blocks.return_value = True
            mock_translator.get_runtime_stats.return_value = {
                "source_label": "Ollama Local (qwen2.5:3b)",
                "requests_today": 1,
            }
            mock_translator.translate_blocks.return_value = [
                TranslatedBlock(
                    id=0,
                    original_text="We must defend the gate.",
                    translated_text="Chúng ta phải bảo vệ cổng thành.",
                    bbox=BBox(10, 10, 180, 24),
                )
            ]

            pipeline = TranslationPipeline(
                config=cfg,
                capturer=mock_capturer,
                ocr_engine=mock_ocr,
                translator=mock_translator,
                cache=temp_cache,
            )
            pipeline.start_fullscreen(dpr=1.0)
            deadline = time.monotonic() + 1.5
            while ocr_calls[0] < 2 and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.02)
            pipeline.shutdown()
            self.assertGreaterEqual(ocr_calls[0], 2, "Expected at least 2 OCR passes on changed background")
            self.assertEqual(
                mock_translator.translate_blocks.call_count,
                1,
                "Text-level dedup (>= 0.90) must prevent calling translator a second time!",
            )

            # Verify default Cloud rate-limit constant is 0.5s and Cloud pacing enforces interval
            self.assertAlmostEqual(CLOUD_MIN_REQUEST_INTERVAL_SECONDS, 0.5, places=2)
            self.assertAlmostEqual(MIN_CLOUD_INTERVAL_SECONDS, 0.5, places=2)
            cloud_cfg = AppConfig(
                source_lang=SourceLang.EN,
                provider="gemini",
                api_key="k1",
                scan_interval_ms=150,
                use_local_mode=False,
            )
            call_times: list[float] = []
            distinct_frames = [
                np.full((100, 200, 3), 240, dtype=np.uint8),
                np.full((100, 200, 3), 10, dtype=np.uint8),
                np.full((100, 200, 3), 10, dtype=np.uint8),
            ]
            d_idx = [0]
            mock_cap2 = MagicMock()
            mock_cap2.capture_fullscreen.side_effect = lambda: (
                distinct_frames[min(d_idx[0], len(distinct_frames) - 1)],
                BBox(0, 0, 200, 100),
            )

            def advancing_capture():
                i = min(d_idx[0], len(distinct_frames) - 1)
                d_idx[0] += 1
                return (distinct_frames[i], BBox(0, 0, 200, 100))

            mock_cap2.capture_fullscreen.side_effect = advancing_capture
            ocr_n = [0]
            mock_ocr2 = MagicMock()
            mock_ocr2.recognize.side_effect = lambda _img, _lang, offset_x=0, offset_y=0: (
                ocr_n.__setitem__(0, ocr_n[0] + 1)
                or [
                    OCRLine(
                        text=f"Completely unique line number {ocr_n[0] * 1111}",
                        bbox=BBox(10, 10, 180, 24),
                        confidence=0.95,
                    )
                ]
            )
            mock_tr2 = MagicMock()
            mock_tr2.cache = temp_cache
            mock_tr2.has_uncached_blocks.return_value = True
            mock_tr2.get_runtime_stats.return_value = {"source_label": "Gemini", "requests_today": 1}

            def timed_translate(blocks, _lang):
                call_times.append(time.monotonic())
                return [
                    TranslatedBlock(
                        id=b.id,
                        original_text=b.text,
                        translated_text=f"VI: {b.text}",
                        bbox=b.bbox,
                    )
                    for b in blocks
                ]

            mock_tr2.translate_blocks.side_effect = timed_translate

            cloud_pipe = TranslationPipeline(
                config=cloud_cfg,
                capturer=mock_cap2,
                ocr_engine=mock_ocr2,
                translator=mock_tr2,
                cache=temp_cache,
                cloud_min_interval_sec=0.45,
            )
            cloud_pipe.start_fullscreen(dpr=1.0)
            deadline = time.monotonic() + 2.0
            while len(call_times) < 2 and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.02)
            cloud_pipe.shutdown()
            self.assertGreaterEqual(len(call_times), 2, "Expected 2 distinct cloud translations")
            self.assertGreaterEqual(
                call_times[1] - call_times[0],
                0.40,
                f"Cloud requests were not paced properly: delta={call_times[1] - call_times[0]:.3f}s",
            )

        # 3) SettingsDialog presets (Groq Free, Gemini AI, Ollama Local) & multi-line keys
        dlg = SettingsDialog(
            AppConfig(source_lang=SourceLang.ZH, provider="gemini", api_key="key1\nkey2"),
            test_callback=lambda _c: (True, "OK"),
        )
        self.assertEqual(dlg.build_config().get_api_keys(), ["key1", "key2"])
        dlg._apply_preset_groq()
        groq_cfg = dlg.build_config()
        self.assertEqual(groq_cfg.provider, "openai_compat")
        self.assertEqual(groq_cfg.api_base_url, "https://api.groq.com/openai/v1")
        self.assertIn("llama-3.3-70b-versatile", groq_cfg.get_model_names())
        self.assertFalse(groq_cfg.use_local_mode)

        dlg._apply_preset_ollama()
        ollama_cfg = dlg.build_config()
        self.assertTrue(ollama_cfg.use_local_mode)
        self.assertEqual(ollama_cfg.local_ollama_model, "qwen2.5:3b")
        dlg.close()

        # 4) FloatingBall right-click Local mode toggle & tooltip telemetry
        ball = FloatingBall(initial_lang=SourceLang.ZH)
        toggled_vals: list[bool] = []
        ball.local_mode_toggled.connect(toggled_vals.append)
        ball.set_runtime_info("Groq (llama-3.3-70b-versatile • Key #2/3)", 42)
        self.assertIn("Groq (llama-3.3-70b-versatile • Key #2/3)", ball.toolTip())
        self.assertIn("42", ball.toolTip())

        menu = ball._build_context_menu()
        local_actions = [a for a in menu.actions() if "Ollama Local" in a.text()]
        self.assertEqual(len(local_actions), 1)
        self.assertTrue(local_actions[0].isCheckable())
        local_actions[0].trigger()
        self.assertEqual(toggled_vals, [True])
        self.assertIn("Xem phim", ball.toolTip())
        ball.close_all()

    def test_12_generation_invalidation_url_filter_merger_and_fullscreen_scale(self) -> None:
        # 1) Generation ID invalidation mid-flight: stale translation MUST be cancelled & NEVER emit blocks_ready
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = CacheManager(db_path=Path(tmpdir) / "gen_cache.db")
            cfg = AppConfig(
                source_lang=SourceLang.EN,
                provider="gemini",
                api_key="k1",
                use_local_mode=True,
            )

            static_frame = np.full((200, 400, 3), 240, dtype=np.uint8)
            scrolled_frame = np.full((200, 400, 3), 30, dtype=np.uint8)
            current_frame = [static_frame]

            mock_capturer = MagicMock()
            mock_capturer.capture_fullscreen.side_effect = lambda: (
                current_frame[0],
                BBox(0, 0, 400, 200),
            )

            mock_ocr = MagicMock()
            mock_ocr.recognize.return_value = [
                OCRLine(text="Old page headline", bbox=BBox(20, 20, 240, 28), confidence=0.96)
            ]

            translate_entered = threading.Event()
            allow_translate_finish = threading.Event()
            translate_calls = [0]

            def slow_translate(blocks, _lang):
                translate_calls[0] += 1
                if translate_calls[0] == 1:
                    translate_entered.set()
                    allow_translate_finish.wait(timeout=2.0)
                return [
                    TranslatedBlock(
                        id=b.id,
                        original_text=b.text,
                        translated_text=f"VI: {b.text}",
                        bbox=b.bbox,
                    )
                    for b in blocks
                ]

            mock_translator = MagicMock()
            mock_translator.cache = temp_cache
            mock_translator.has_uncached_blocks.return_value = True
            mock_translator.min_cloud_interval = 0.5
            mock_translator.translate_blocks.side_effect = slow_translate

            pipeline = TranslationPipeline(
                config=cfg,
                capturer=mock_capturer,
                ocr_engine=mock_ocr,
                translator=mock_translator,
                cache=temp_cache,
            )

            emitted_blocks: list[list[TranslatedBlock]] = []
            clear_count = [0]
            pipeline.blocks_ready.connect(
                lambda blks, _dpr: emitted_blocks.append(blks),
                Qt.ConnectionType.QueuedConnection,
            )
            pipeline.clear_requested.connect(
                lambda: clear_count.__setitem__(0, clear_count[0] + 1),
                Qt.ConnectionType.QueuedConnection,
            )

            pipeline.start_fullscreen(dpr=1.0)
            self.assertTrue(translate_entered.wait(timeout=1.5), "Worker did not enter translate_blocks")
            gen_before = pipeline.generation

            # Simulate user scrolling while AI request is in flight:
            # Motion Watcher (Thread 1) MUST NOT be blocked by Worker (Thread 2),
            # must bump generation_id, and must emit clear_requested in <200ms!
            current_frame[0] = scrolled_frame
            t_scroll = time.monotonic()
            while pipeline.generation == gen_before and (time.monotonic() - t_scroll) < 0.5:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            self.assertGreater(pipeline.generation, gen_before, "Motion Watcher did not bump generation_id while Worker was blocked")
            QCoreApplication.processEvents()
            self.assertGreaterEqual(clear_count[0], 1, "clear_requested was not emitted immediately on motion")

            # Also test explicit mid-flight generation bump right before releasing stale AI call
            pipeline.bump_generation()
            allow_translate_finish.set()
            time.sleep(0.08)
            QCoreApplication.processEvents()

            # Pause before 220ms settle completes so only the stale gen_before could ever have emitted
            pipeline.pause()
            QCoreApplication.processEvents()
            self.assertEqual(
                len(emitted_blocks),
                0,
                f"Stale translation must NOT emit blocks_ready after generation_id changed: {emitted_blocks}",
            )
            pipeline.shutdown()

            # 2) URL & browser noise filtering (both unit-level and end-to-end pipeline)
            url_sample = "economist.com/subscribe?campaign=summer&utm_medium=cpc&utm_source=google"
            self.assertTrue(is_url_or_noise_text(url_sample))
            self.assertTrue(is_url_or_noise_text("https://news.ycombinator.com/item?id=12345"))
            self.assertTrue(is_url_or_noise_text("www.example.org"))
            self.assertTrue(is_url_or_noise_text("abcdefghijklmnopqrstuvwxyz0123456789"))
            # Normal English and long CJK lines without spaces MUST NOT be filtered out!
            self.assertFalse(is_url_or_noise_text("The global economy enters a new phase."))
            self.assertFalse(
                is_url_or_noise_text("这是一段超过三十个字符的正常中文段落内容没有任何空格也不应该被过滤掉")
            )

            screen_1080p = BBox(0, 0, 1920, 1080)
            sample_lines = [
                OCRLine(text=url_sample, bbox=BBox(200, 300, 620, 22), confidence=0.98),
                OCRLine(text="Browser Tab Title", bbox=BBox(120, 14, 180, 20), confidence=0.97),
                OCRLine(text="10:35 AM", bbox=BBox(1820, 1042, 80, 20), confidence=0.99),  # Taskbar
                OCRLine(text="Tiny caption", bbox=BBox(200, 400, 90, 8), confidence=0.95),  # < 10px logical
                OCRLine(text="Blurry artifact", bbox=BBox(200, 450, 120, 24), confidence=0.58),  # < 0.65
                OCRLine(text="Valid article headline", bbox=BBox(200, 220, 360, 32), confidence=0.96),
            ]
            kept = filter_ocr_lines(
                sample_lines,
                min_confidence=0.65,
                dpr=1.0,
                is_fullscreen=True,
                screen_bbox=screen_1080p,
            )
            self.assertEqual([ln.text for ln in kept], ["Valid article headline"])

            # Verify end-to-end in TranslationPipeline that URL line is never sent to translator
            url_cache = CacheManager(db_path=Path(tmpdir) / "url_cache.db")
            sent_texts: list[str] = []
            url_done = threading.Event()

            mock_cap_url = MagicMock()
            mock_cap_url.capture_fullscreen.return_value = (
                np.full((1080, 1920, 3), 255, dtype=np.uint8),
                screen_1080p,
            )
            mock_ocr_url = MagicMock()
            mock_ocr_url.recognize.return_value = [
                OCRLine(text=url_sample, bbox=BBox(200, 300, 620, 22), confidence=0.99),
                OCRLine(text="Real paragraph text", bbox=BBox(200, 360, 300, 26), confidence=0.96),
            ]
            mock_tr_url = MagicMock()
            mock_tr_url.cache = url_cache
            mock_tr_url.has_uncached_blocks.return_value = True
            mock_tr_url.min_cloud_interval = 0.5

            def capture_sent(blocks, _lang):
                for b in blocks:
                    sent_texts.append(b.text)
                url_done.set()
                return [
                    TranslatedBlock(
                        id=b.id,
                        original_text=b.text,
                        translated_text=f"VI: {b.text}",
                        bbox=b.bbox,
                    )
                    for b in blocks
                ]

            mock_tr_url.translate_blocks.side_effect = capture_sent

            url_pipe = TranslationPipeline(
                config=cfg,
                capturer=mock_cap_url,
                ocr_engine=mock_ocr_url,
                translator=mock_tr_url,
                cache=url_cache,
            )
            url_pipe.start_fullscreen(dpr=1.0)
            self.assertTrue(url_done.wait(timeout=1.5), "URL filter pipeline test timed out")
            url_pipe.shutdown()
            self.assertEqual(sent_texts, ["Real paragraph text"])
            self.assertFalse(any("economist.com" in t or "utm_medium" in t for t in sent_texts))

            # 3) Strict text_merger rules: >35% height diff, <30% horiz overlap, & background color diff
            # (a) Height diff > 35% (20px vs 30px -> ratio 1.50 > 1.35) MUST NOT merge
            diff_h = merge_ocr_lines(
                [
                    OCRLine(text="Large Title", bbox=BBox(100, 100, 250, 32), confidence=0.95),
                    OCRLine(text="Small subtitle line", bbox=BBox(100, 136, 250, 18), confidence=0.95),
                ],
                SourceLang.EN,
            )
            self.assertEqual(len(diff_h), 2, "Lines with >35% height difference must not merge")

            # (b) Horizontal overlap < 30% MUST NOT merge
            low_ov = merge_ocr_lines(
                [
                    OCRLine(text="Left element", bbox=BBox(100, 100, 200, 24), confidence=0.95),
                    OCRLine(text="Shifted right", bbox=BBox(270, 128, 200, 24), confidence=0.95),  # ov=30/200=15%
                ],
                SourceLang.EN,
            )
            self.assertEqual(len(low_ov), 2, "Lines with <30% horizontal overlap must not merge")

            # (c) Sharp background color difference (white top strip vs dark bottom card) MUST NOT merge
            split_bg = np.zeros((200, 400, 3), dtype=np.uint8)
            split_bg[:100, :] = (250, 250, 250)  # White top half
            split_bg[100:, :] = (25, 25, 30)     # Dark bottom half
            diff_bg = merge_ocr_lines(
                [
                    OCRLine(text="Top light text", bbox=BBox(50, 68, 220, 24), confidence=0.95),
                    OCRLine(text="Bottom dark text", bbox=BBox(50, 106, 220, 24), confidence=0.95),
                ],
                SourceLang.EN,
                image_bgr=split_bg,
            )
            self.assertEqual(len(diff_bg), 2, "Lines on sharply different backgrounds must not merge")

            # 4) Fullscreen >1280px downscaling recovers exact physical BBox coordinates; REGION keeps 100%
            big_img = np.full((1440, 2560, 3), 255, dtype=np.uint8)
            seen_shapes: list[tuple[int, int]] = []

            class _FakeOutput:
                boxes = [[[100.0, 200.0], [300.0, 200.0], [300.0, 220.0], [100.0, 220.0]]]
                txts = ["Scaled headline"]
                scores = [0.95]

            def fake_infer(arr, text_score=0.65):
                seen_shapes.append((arr.shape[0], arr.shape[1]))
                return _FakeOutput()

            fake_lock = threading.Lock()
            with patch.object(self.ocr_engine, "_get_engine", return_value=(fake_infer, fake_lock)):
                fs_lines = self.ocr_engine.recognize(
                    big_img,
                    SourceLang.EN,
                    offset_x=10,
                    offset_y=20,
                    is_fullscreen=True,
                    dpr=1.0,
                )
                reg_lines = self.ocr_engine.recognize(
                    big_img,
                    SourceLang.EN,
                    offset_x=10,
                    offset_y=20,
                    is_fullscreen=False,
                    dpr=1.0,
                )

            self.assertEqual(seen_shapes[0], (720, 1280), "FULLSCREEN >1280px must downscale to 1280px width")
            self.assertEqual(seen_shapes[1], (1440, 2560), "REGION mode must keep 100% original resolution")
            self.assertEqual(len(fs_lines), 1)
            # (100..300, 200..220) * 2.0 + (10, 20) -> BBox(210, 420, 400, 40)
            self.assertEqual(fs_lines[0].bbox, BBox(210, 420, 400, 40))
            self.assertEqual(reg_lines[0].bbox, BBox(110, 220, 200, 20))

            # 5) REGION mode MUST NOT emit clear_requested when video background moves
            reg_cache = CacheManager(db_path=Path(tmpdir) / "reg_cache.db")
            reg_frames = [
                np.full((120, 300, 3), 230, dtype=np.uint8),
                np.full((120, 300, 3), 40, dtype=np.uint8),
                np.full((120, 300, 3), 180, dtype=np.uint8),
            ]
            rf_idx = [0]
            mock_cap_reg = MagicMock()
            mock_cap_reg.get_primary_monitor_bbox.return_value = BBox(0, 0, 1920, 1080)
            mock_cap_reg.capture_region.side_effect = lambda _bbox: reg_frames[
                min(rf_idx.__setitem__(0, rf_idx[0] + 1) or rf_idx[0] - 1, len(reg_frames) - 1)
            ]
            mock_ocr_reg = MagicMock()
            mock_ocr_reg.recognize.return_value = [
                OCRLine(text="Movie subtitle stays steady", bbox=BBox(20, 40, 220, 24), confidence=0.95)
            ]
            mock_tr_reg = MagicMock()
            mock_tr_reg.cache = reg_cache
            mock_tr_reg.has_uncached_blocks.return_value = True
            mock_tr_reg.translate_blocks.return_value = [
                TranslatedBlock(
                    id=0,
                    original_text="Movie subtitle stays steady",
                    translated_text="Phụ đề phim giữ ổn định",
                    bbox=BBox(20, 40, 220, 24),
                )
            ]
            reg_clears = [0]
            reg_pipe = TranslationPipeline(
                config=cfg,
                capturer=mock_cap_reg,
                ocr_engine=mock_ocr_reg,
                translator=mock_tr_reg,
                cache=reg_cache,
            )
            reg_pipe.clear_requested.connect(
                lambda: reg_clears.__setitem__(0, reg_clears[0] + 1),
                Qt.ConnectionType.QueuedConnection,
            )
            reg_pipe.start_region((100, 800, 300, 120), dpr=1.0)
            time.sleep(0.30)
            QCoreApplication.processEvents()
            reg_pipe.shutdown()
            self.assertEqual(reg_clears[0], 0, "REGION mode must NOT blank overlay on background motion")

            # 6) Progressive cache-first rendering: cached block renders immediately before slow AI finishes
            prog_cache = CacheManager(db_path=Path(tmpdir) / "prog_cache.db")
            prog_cache.set(SourceLang.EN, cfg.style_preset, "Cached heading", "Tiêu đề đã lưu")

            ai_gate = threading.Event()
            ai_entered = threading.Event()
            ai_seen_texts: list[str] = []

            mock_cap_prog = MagicMock()
            mock_cap_prog.capture_fullscreen.return_value = (
                np.full((240, 480, 3), 255, dtype=np.uint8),
                BBox(0, 0, 480, 240),
            )
            mock_ocr_prog = MagicMock()
            mock_ocr_prog.recognize.return_value = [
                OCRLine(text="Cached heading", bbox=BBox(20, 20, 220, 26), confidence=0.97),
                OCRLine(text="Fresh uncached sentence", bbox=BBox(20, 110, 280, 26), confidence=0.96),
            ]
            mock_tr_prog = MagicMock()
            mock_tr_prog.cache = prog_cache
            mock_tr_prog.has_uncached_blocks.return_value = True

            def gated_ai(blocks, _lang):
                for b in blocks:
                    ai_seen_texts.append(b.text)
                ai_entered.set()
                ai_gate.wait(timeout=2.0)
                return [
                    TranslatedBlock(
                        id=b.id,
                        original_text=b.text,
                        translated_text="Câu mới chưa lưu",
                        bbox=b.bbox,
                    )
                    for b in blocks
                ]

            mock_tr_prog.translate_blocks.side_effect = gated_ai
            prog_emissions: list[list[TranslatedBlock]] = []
            prog_pipe = TranslationPipeline(
                config=cfg,
                capturer=mock_cap_prog,
                ocr_engine=mock_ocr_prog,
                translator=mock_tr_prog,
                cache=prog_cache,
            )
            prog_pipe.blocks_ready.connect(
                lambda blks, _dpr: prog_emissions.append(list(blks)),
                Qt.ConnectionType.QueuedConnection,
            )
            prog_pipe.start_fullscreen(dpr=1.0)
            self.assertTrue(ai_entered.wait(timeout=1.5), "Worker did not enter AI call for uncached block")
            QCoreApplication.processEvents()
            # Before AI completes, the cached block MUST already be emitted!
            self.assertGreaterEqual(len(prog_emissions), 1, "Cached block should emit before AI returns")
            self.assertEqual([b.translated_text for b in prog_emissions[0]], ["Tiêu đề đã lưu"])
            self.assertEqual(ai_seen_texts, ["Fresh uncached sentence"])

            ai_gate.set()
            deadline = time.monotonic() + 1.5
            while len(prog_emissions) < 2 and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)
            prog_pipe.shutdown()
            self.assertGreaterEqual(len(prog_emissions), 2)
            self.assertEqual(
                [b.translated_text for b in prog_emissions[-1]],
                ["Tiêu đề đã lưu", "Câu mới chưa lưu"],
            )

    def test_13_overload_503_timeout_180s_cooldown_and_region_instant_clear(self) -> None:
        # 1) Verify updated timeouts, 180s overload cooldown, and default Gemini model
        self.assertAlmostEqual(REQUEST_TIMEOUT_SECONDS, 3.5, places=2)
        self.assertAlmostEqual(LOCAL_OLLAMA_TIMEOUT_SECONDS, 6.0, places=2)
        self.assertAlmostEqual(OVERLOAD_COOLDOWN_SECONDS, 180.0, places=2)

        default_cfg = AppConfig()
        self.assertEqual(default_cfg.get_model_names(), ["gemini-3.5-flash-lite"])
        self.assertNotIn("gemini-3.1-flash-lite", default_cfg.get_model_names())

        # 2) Verify HTTP 503 and ReadTimeout put slot into 180s cooldown with ZERO same-slot retries
        now = [2000.0]

        def fake_clock() -> float:
            return now[0]

        cfg_pool = AppConfig(
            source_lang=SourceLang.EN,
            provider="gemini",
            api_key="key-1",
            model_name="gemini-3.1-flash-lite, gemini-3.5-flash-lite",
            use_local_mode=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cache = CacheManager(db_path=Path(tmpdir) / "overload_cache.db")
            tr = SmartTranslator(
                cfg_pool,
                cache=cache,
                clock=fake_clock,
            )
            self.assertAlmostEqual(tr.timeout, 3.5, places=2)

            called_models: list[str] = []
            seen_timeouts: list[float] = []
            google_calls = [0]

            def fake_request(method: str, url: str, **kwargs):
                seen_timeouts.append(float(kwargs.get("timeout", -1)))
                resp = MagicMock()
                if "translate.googleapis.com" in url:
                    google_calls[0] += 1
                    resp.status_code = 200
                    resp.json.return_value = [[["Dịch Google Fallback", "src", None, None, 10]], None, "en"]
                    return resp

                if "gemini-3.1-flash-lite" in url:
                    called_models.append("gemini-3.1-flash-lite")
                    if now[0] < 2180.0:
                        resp.status_code = 503
                        resp.text = '{"error":{"message":"Model overloaded"}}'
                        resp.json.return_value = {"error": {"message": "Model overloaded"}}
                        return resp
                elif "gemini-3.5-flash-lite" in url:
                    called_models.append("gemini-3.5-flash-lite")
                    if 2050.0 <= now[0] < 2230.0:
                        raise requests.ReadTimeout("Read timed out after 3.5s")

                resp.status_code = 200
                resp.json.return_value = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": '{"translations":[{"id":0,"text":"Dịch chuẩn nhanh"}]}'}
                                ]
                            }
                        }
                    ]
                }
                return resp

            with patch.object(tr._session, "request", side_effect=fake_request):
                # Call 1 (t=2000): gemini-3.1-flash-lite returns 503 -> NO retry, immediate 180s cooldown,
                # immediately rotates to gemini-3.5-flash-lite!
                out1 = tr.translate_blocks(
                    [TextBlock(id=0, text="First sentence", bbox=BBox(0, 0, 120, 24))],
                    SourceLang.EN,
                )
                self.assertEqual(out1[0].translated_text, "Dịch chuẩn nhanh")
                self.assertEqual(called_models, ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])
                self.assertTrue(all(abs(t - 3.5) < 0.01 for t in seen_timeouts))
                self.assertTrue(tr.is_in_cooldown("gemini", "key-1", "gemini-3.1-flash-lite"))
                self.assertAlmostEqual(
                    tr.cooldown_remaining("gemini", "key-1", "gemini-3.1-flash-lite"),
                    180.0,
                    places=1,
                )

                # Call 2 (t=2030 — 30s later): dead 503 slot MUST STILL be skipped (no 30s re-hit)!
                now[0] = 2030.0
                called_models.clear()
                out2 = tr.translate_blocks(
                    [TextBlock(id=0, text="Second sentence", bbox=BBox(0, 0, 120, 24))],
                    SourceLang.EN,
                )
                self.assertEqual(out2[0].translated_text, "Dịch chuẩn nhanh")
                self.assertEqual(called_models, ["gemini-3.5-flash-lite"])

                # Call 3 (t=2050): gemini-3.5-flash-lite raises ReadTimeout -> NO retry, 180s cooldown,
                # falls back immediately to free_fallback since both cloud slots are cooling!
                now[0] = 2050.0
                called_models.clear()
                out3 = tr.translate_blocks(
                    [TextBlock(id=0, text="Third sentence", bbox=BBox(0, 0, 120, 24))],
                    SourceLang.EN,
                )
                self.assertEqual(out3[0].translated_text, "Dịch Google Fallback")
                self.assertEqual(called_models, ["gemini-3.5-flash-lite"])
                self.assertEqual(google_calls[0], 1)
                self.assertTrue(tr.is_in_cooldown("gemini", "key-1", "gemini-3.5-flash-lite"))
                self.assertAlmostEqual(
                    tr.cooldown_remaining("gemini", "key-1", "gemini-3.5-flash-lite"),
                    180.0,
                    places=1,
                )

                # Call 4 (t=2179 — 179s after 503): BOTH slots still in 180s cooldown -> 0 cloud calls!
                now[0] = 2179.0
                called_models.clear()
                out4 = tr.translate_blocks(
                    [TextBlock(id=0, text="Fourth sentence", bbox=BBox(0, 0, 120, 24))],
                    SourceLang.EN,
                )
                self.assertEqual(out4[0].translated_text, "Dịch Google Fallback")
                self.assertEqual(called_models, [])
                self.assertEqual(google_calls[0], 2)

                # Call 5 (t=2181 — >180s after 503): gemini-3.1-flash-lite recovers automatically!
                now[0] = 2181.0
                called_models.clear()
                out5 = tr.translate_blocks(
                    [TextBlock(id=0, text="Fifth sentence", bbox=BBox(0, 0, 120, 24))],
                    SourceLang.EN,
                )
                self.assertEqual(out5[0].translated_text, "Dịch chuẩn nhanh")
                self.assertEqual(called_models, ["gemini-3.1-flash-lite"])
                # gemini-3.5-flash-lite (timed out at 2050 -> until 2230) is STILL cooling!
                self.assertTrue(tr.is_in_cooldown("gemini", "key-1", "gemini-3.5-flash-lite"))

            cache.close()

            # 3) REGION mode: OCR detects changed text (<0.65 similarity) while old API call is blocked,
            # immediately clears overlay, cancels late sentence A, translates sentence B,
            # and clears overlay immediately when text disappears ([]).
            reg_cache = CacheManager(db_path=Path(tmpdir) / "reg_instant_cache.db")
            reg_cfg = AppConfig(
                source_lang=SourceLang.EN,
                provider="gemini",
                api_key="k1",
                use_local_mode=True,
            )

            frame_val = [240]
            ocr_text_state = [["Old dialogue sentence alpha"]]

            mock_cap = MagicMock()
            mock_cap.get_primary_monitor_bbox.return_value = BBox(0, 0, 1920, 1080)
            mock_cap.capture_region.side_effect = lambda _bbox: np.full(
                (140, 420, 3), frame_val[0], dtype=np.uint8
            )

            def dynamic_ocr(_img, _lang, offset_x=0, offset_y=0):
                texts = list(ocr_text_state[0])
                return [
                    OCRLine(text=t, bbox=BBox(offset_x + 20, offset_y + 30, 340, 26), confidence=0.96)
                    for t in texts
                ]

            mock_ocr = MagicMock()
            mock_ocr.recognize.side_effect = dynamic_ocr

            sent_a_started = threading.Event()
            release_sent_a = threading.Event()
            sent_b_done = threading.Event()

            def async_translate(blocks, _lang):
                txt = blocks[0].text
                if "alpha" in txt:
                    sent_a_started.set()
                    release_sent_a.wait(timeout=2.5)
                    return [
                        TranslatedBlock(
                            id=b.id,
                            original_text=b.text,
                            translated_text="BẢN DỊCH CŨ ALPHA",
                            bbox=b.bbox,
                        )
                        for b in blocks
                    ]
                out = [
                    TranslatedBlock(
                        id=b.id,
                        original_text=b.text,
                        translated_text="BẢN DỊCH MỚI BETA",
                        bbox=b.bbox,
                    )
                    for b in blocks
                ]
                sent_b_done.set()
                return out

            mock_tr = MagicMock()
            mock_tr.cache = reg_cache
            mock_tr.has_uncached_blocks.return_value = True
            mock_tr.translate_blocks.side_effect = async_translate

            emitted: list[list[str]] = []
            clears = [0]

            pipe = TranslationPipeline(
                config=reg_cfg,
                capturer=mock_cap,
                ocr_engine=mock_ocr,
                translator=mock_tr,
                cache=reg_cache,
                region_ocr_interval_sec=0.12,
            )
            pipe.blocks_ready.connect(
                lambda blks, _dpr: emitted.append([b.translated_text for b in blks]),
                Qt.ConnectionType.QueuedConnection,
            )
            pipe.clear_requested.connect(
                lambda: clears.__setitem__(0, clears[0] + 1),
                Qt.ConnectionType.QueuedConnection,
            )

            pipe.start_region((100, 700, 420, 140), dpr=1.0)
            self.assertTrue(sent_a_started.wait(timeout=1.5), "Sentence A did not start translating")
            gen_a = pipe.generation

            # While Sentence A is STILL blocked in ThreadPoolExecutor, user scrolls / subtitle changes to Beta!
            ocr_text_state[0] = ["Completely different subtitle beta"]
            frame_val[0] = 40  # Trigger pixel diff inside region

            self.assertTrue(
                sent_b_done.wait(timeout=1.5),
                "REGION OCR/Executor was blocked by slow Sentence A and failed to translate Beta!",
            )
            deadline = time.monotonic() + 1.0
            while not emitted and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)

            self.assertGreater(pipe.generation, gen_a, "generation_id must increment when REGION text changes")
            self.assertEqual(emitted[-1], ["BẢN DỊCH MỚI BETA"])

            # Now release slow Sentence A -> its late response MUST be discarded by generation_id!
            release_sent_a.set()
            time.sleep(0.08)
            QCoreApplication.processEvents()
            self.assertFalse(
                any("BẢN DỊCH CŨ ALPHA" in batch for batch in emitted),
                f"Stale REGION translation Alpha must NEVER be emitted: {emitted}",
            )

            # Now change to completely different text Gamma while Beta is displayed -> MUST emit clear_requested!
            clears_before_change = clears[0]
            ocr_text_state[0] = ["Another brand new paragraph gamma"]
            frame_val[0] = 200
            deadline = time.monotonic() + 1.0
            while clears[0] == clears_before_change and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)
            self.assertGreater(
                clears[0],
                clears_before_change,
                "REGION mode must immediately emit clear_requested when OCR text similarity < 0.65",
            )

            # Wait briefly for Gamma emit, then make region text disappear ([]) -> MUST emit clear_requested immediately!
            time.sleep(0.15)
            QCoreApplication.processEvents()
            clears_before_empty = clears[0]
            ocr_text_state[0] = []
            frame_val[0] = 10
            deadline = time.monotonic() + 1.0
            while clears[0] == clears_before_empty and time.monotonic() < deadline:
                QCoreApplication.processEvents()
                time.sleep(0.01)
            self.assertGreater(
                clears[0],
                clears_before_empty,
                "REGION mode must immediately emit clear_requested when OCR detects 0 blocks",
            )

            pipe.shutdown()

    def test_14_color_sampler_overlay_bounds_styles_and_session_pooling(self) -> None:
        # 1) AppConfig persistence for text_color_mode & region_bg_style
        cfg_style = AppConfig(text_color_mode="yellow", region_bg_style="transparent_outline")
        reloaded_style = AppConfig.from_dict(cfg_style.to_dict())
        self.assertEqual(reloaded_style.text_color_mode, "yellow")
        self.assertEqual(reloaded_style.region_bg_style, "transparent_outline")
        # Invalid values fall back safely
        fallback_style = AppConfig(text_color_mode="neon_pink", region_bg_style="unknown_bg")
        self.assertEqual(fallback_style.text_color_mode, "original")
        self.assertEqual(fallback_style.region_bg_style, "frosted_dark")

        # 2) color_sampler: accurately extracts white (stabilized to #FFFFFF) & yellow ink on dark scene
        dark_scene_white = np.zeros((120, 320, 3), dtype=np.uint8)
        dark_scene_white[:, :] = (26, 20, 18)  # BGR for dark RGB(18, 20, 26)
        # Slightly tinted near-white subtitle strokes RGB(224, 228, 236) -> BGR(236, 228, 224)
        dark_scene_white[48:66, 60:240] = (236, 228, 224)
        bg_w, fg_w = sample_block_colors(dark_scene_white, BBox(40, 36, 220, 44))
        self.assertEqual(fg_w, (255, 255, 255), f"Near-white subtitle should stabilize to #FFFFFF, got {fg_w}")
        self.assertLess(bg_w[0], 40)

        dark_scene_yellow = np.zeros((120, 320, 3), dtype=np.uint8)
        dark_scene_yellow[:, :] = (24, 18, 16)  # BGR for dark RGB(16, 18, 24)
        # Thin yellow subtitle strokes (~10% area) RGB(255, 224, 102) -> BGR(102, 224, 255)
        dark_scene_yellow[52:60, 70:200] = (102, 224, 255)
        _bg_y, fg_y = sample_block_colors(dark_scene_yellow, BBox(40, 36, 220, 44))
        self.assertGreaterEqual(fg_y[0], 240, f"Yellow ink red channel too low: {fg_y}")
        self.assertGreaterEqual(fg_y[1], 205, f"Yellow ink green channel too low: {fg_y}")
        self.assertLessEqual(fg_y[2], 125, f"Yellow ink blue channel too high (washed out): {fg_y}")

        # 3) overlay_canvas: 0.8s border auto-hide, strict inner_rect bounds (zero overflow), styles & alignment
        overlay = OverlayCanvas()
        overlay.setGeometry(0, 0, 1280, 720)
        overlay.set_active_region(QRect(100, 500, 600, 120), flash_ms=80)
        self.assertTrue(overlay.is_region_border_visible)
        deadline = time.monotonic() + 0.5
        while overlay.is_region_border_visible and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        self.assertFalse(overlay.is_region_border_visible, "Region border did not auto-hide after timer")

        long_subtitle = (
            "Đây là một câu phụ đề cực kỳ dài để kiểm tra rằng thuật toán tìm kiếm nhị phân "
            "và cắt gọn dấu ba chấm không bao giờ cho phép chữ tràn ra ngoài khung chứa"
        )
        tight_box = BBox(120, 520, 260, 36)
        short_box = BBox(120, 570, 260, 36)
        overlay.set_blocks(
            [
                TranslatedBlock(
                    id=0,
                    original_text="Very long text",
                    translated_text=long_subtitle,
                    bbox=tight_box,
                    bg_color=(20, 24, 30),
                    fg_color=(255, 255, 255),
                    line_count=1,
                ),
                TranslatedBlock(
                    id=1,
                    original_text="Short line",
                    translated_text="Câu ngắn gọn",
                    bbox=short_box,
                    bg_color=(20, 24, 30),
                    fg_color=(255, 224, 102),
                    line_count=1,
                ),
            ],
            dpr=1.0,
        )

        # Verify every prepared block fits strictly inside inner_rect and never expands box height!
        prepared = overlay.prepared_blocks
        self.assertEqual(len(prepared), 2)
        measure_flags = int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap)
        for item, orig_bbox in zip(prepared, (tight_box, short_box)):
            self.assertLessEqual(item.rect.height(), orig_bbox.h, "Box height must NEVER expand")
            self.assertEqual(item.alignment, Qt.AlignmentFlag.AlignCenter, "REGION 1-2 line subtitle should center")
            f = QFont("Segoe UI")
            f.setPixelSize(item.font_px)
            br = QFontMetricsF(f).boundingRect(
                QRectF(0.0, 0.0, float(item.inner_rect.width()), 100_000.0),
                measure_flags,
                item.text,
            )
            self.assertLessEqual(
                br.width(),
                item.inner_rect.width() + 1.0,
                f"Text overflowed inner_rect width: {br.width()} > {item.inner_rect.width()} ({item.text!r})",
            )
            self.assertLessEqual(
                br.height(),
                item.inner_rect.height() + 1.0,
                f"Text overflowed inner_rect height: {br.height()} > {item.inner_rect.height()} ({item.text!r})",
            )

        # Cycle through all text_color_mode and region_bg_style combinations without crashing
        overlay.show()
        for bg_style in ("frosted_dark", "transparent_outline", "match_bg"):
            overlay.set_region_bg_style(bg_style)
            for color_mode in ("original", "white", "yellow", "cyan", "black"):
                overlay.set_text_color_mode(color_mode)
                overlay.repaint()
                QCoreApplication.processEvents()

        # Verify FULLSCREEN mode aligns left
        overlay.set_active_region(None)
        self.assertEqual(
            overlay.prepared_blocks[0].alignment,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        overlay.hide()
        overlay.close()

        # 4) FloatingBall quick color swatches & region background style toggle
        ball = FloatingBall(initial_lang=SourceLang.EN)
        picked_colors: list[str] = []
        picked_bgs: list[str] = []
        ball.text_color_mode_changed.connect(picked_colors.append)
        ball.region_bg_style_changed.connect(picked_bgs.append)
        ball._lang_popup._color_buttons["yellow"].click()
        ball._lang_popup._bg_toggle_btn.click()
        self.assertEqual(picked_colors, ["yellow"])
        self.assertEqual(picked_bgs, ["transparent_outline"])
        ball.close_all()

        # 5) translator.py Keep-Alive requests.Session, Ollama keep_alive/max_tokens, fast REGION intervals, & prompts
        self.assertAlmostEqual(REGION_MIN_CLOUD_INTERVAL_SECONDS, 0.25, places=2)
        self.assertAlmostEqual(REGION_OCR_INTERVAL_SECONDS, 0.16, places=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = CacheManager(db_path=Path(tmpdir) / "sess_cache.db")
            ollama_cfg = AppConfig(
                source_lang=SourceLang.JA,
                use_local_mode=True,
                local_ollama_url="http://localhost:11434/v1",
                local_ollama_model="qwen2.5:3b",
            )
            tr = SmartTranslator(ollama_cfg, cache=cache)
            self.assertIsInstance(tr._session, requests.Session)
            self.assertEqual(tr._session.headers.get("Connection"), "keep-alive")
            self.assertAlmostEqual(tr.region_min_cloud_interval, 0.25, places=2)

            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": '{"translations":[{"id":0,"text":"Xin chào!"}]}'}}]
            }
            with patch.object(tr._session, "request", return_value=mock_resp) as mock_req:
                out = tr.translate_blocks(
                    [TextBlock(id=0, text="こんにちは", bbox=BBox(0, 0, 100, 24), line_count=2)],
                    SourceLang.JA,
                )
                self.assertEqual(out[0].translated_text, "Xin chào!")
                self.assertEqual(out[0].line_count, 2)
                sent_body = mock_req.call_args.kwargs["json"]
                self.assertEqual(sent_body.get("keep_alive"), "30m")
                self.assertIsInstance(sent_body.get("max_tokens"), int)
                self.assertGreaterEqual(sent_body["max_tokens"], 96)
            cache.close()

        # Verify concise upgraded prompts for all 3 source languages
        for lang in (SourceLang.ZH, SourceLang.EN, SourceLang.JA):
            prompt = build_system_prompt(lang, "natural")
            self.assertIn("TUYỆT ĐỐI KHÔNG dịch từng chữ", prompt)
            self.assertIn('"translations"', prompt)

    def test_15_hotkeys_ctrl_alt_esc_h_and_floating_ball_auto_hide(self) -> None:
        # 1) HotkeyManager registers ctrl+alt+esc & ctrl+alt+h (and never bare ctrl+esc)
        combo_names = [combo for combo, _act in KEYBOARD_HOTKEY_COMBOS]
        self.assertIn("ctrl+alt+esc", combo_names)
        self.assertIn("ctrl+alt+h", combo_names)
        self.assertIn("ctrl+alt+d", combo_names)
        self.assertIn("ctrl+alt+t", combo_names)
        self.assertNotIn("ctrl+esc", combo_names)

        hk = HotkeyManager()
        toggle_fired = [0]
        exit_fired = [0]
        hk.toggle_ball_requested.connect(lambda: toggle_fired.__setitem__(0, toggle_fired[0] + 1))
        hk.exit_requested.connect(lambda: exit_fired.__setitem__(0, exit_fired[0] + 1))

        self.assertTrue(hk.start())
        self.assertIn("ctrl+alt+esc", hk.registered_combos)
        self.assertIn("ctrl+alt+h", hk.registered_combos)
        self.assertNotIn("ctrl+esc", hk.registered_combos)

        hk._dispatch_on_main_thread("toggle_ball")
        hk._dispatch_on_main_thread("exit")
        QCoreApplication.processEvents()
        self.assertEqual(toggle_fired[0], 1)
        self.assertEqual(exit_fired[0], 1)
        hk.stop()

        # 2) FloatingBall hide_completely(), show_ball(), toggle_visibility() & hotkey labels
        ball = FloatingBall(initial_lang=SourceLang.EN)
        ball.show()
        QCoreApplication.processEvents()
        orig_pos = ball.pos()

        tip = ball.toolTip()
        self.assertIn("Ctrl + Alt + H", tip)
        self.assertIn("Ctrl + Alt + D", tip)
        self.assertIn("Ctrl + Alt + T", tip)
        self.assertIn("Ctrl + Alt + Esc", tip)

        menu = ball._build_context_menu()
        menu_texts = [a.text() for a in menu.actions()]
        self.assertTrue(any("Ctrl + Alt + Esc" in t for t in menu_texts))
        self.assertTrue(any("Ctrl + Alt + H" in t for t in menu_texts))

        # Expand satellites and show popup, then hide_completely() -> everything hidden cleanly
        ball._expand_menu()
        ball._lang_popup.show()
        QCoreApplication.processEvents()
        ball.hide_completely()
        QCoreApplication.processEvents()
        self.assertFalse(ball.isVisible())
        self.assertFalse(ball._lang_popup.isVisible())
        self.assertTrue(all(not sat.isVisible() for sat in ball._satellites))

        # show_ball() restores position in collapsed state
        ball.show_ball()
        QCoreApplication.processEvents()
        self.assertTrue(ball.isVisible())
        self.assertEqual(ball.pos(), orig_pos)
        self.assertTrue(all(not sat.isVisible() for sat in ball._satellites))

        # toggle_visibility() flips cleanly
        ball.toggle_visibility()
        QCoreApplication.processEvents()
        self.assertFalse(ball.isVisible())
        ball.toggle_visibility()
        QCoreApplication.processEvents()
        self.assertTrue(ball.isVisible())
        ball.close_all()

        # 3) LumenTransApp auto-hide flow on FULLSCREEN, REGION select, REGION cancel, & Ctrl+Alt+H
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = ConfigManager(Path(tmpdir) / "config.json")
            tmp_db = Path(tmpdir) / "auto_hide_cache.db"
            with patch.object(cache_manager_mod, "DEFAULT_CACHE_DB_PATH", tmp_db):
                controller = main_mod.LumenTransApp(config_manager=tmp_cfg)
                with (
                    patch.object(controller.pipeline, "start_fullscreen"),
                    patch.object(controller.pipeline, "start_region"),
                    patch.object(controller.region_selector, "start_selection"),
                ):
                    controller.start()
                    QCoreApplication.processEvents()
                    self.assertTrue(controller.floating_ball.isVisible())

                    # FULLSCREEN immediately hides ball
                    controller._on_fullscreen_mode_requested()
                    QCoreApplication.processEvents()
                    self.assertFalse(controller.floating_ball.isVisible())

                    # Ctrl+Alt+H brings ball back
                    controller.hotkey_manager._dispatch_on_main_thread("toggle_ball")
                    QCoreApplication.processEvents()
                    self.assertTrue(controller.floating_ball.isVisible())

                    # REGION drag hides ball; cancelling restores ball
                    controller._on_region_mode_requested()
                    QCoreApplication.processEvents()
                    self.assertFalse(controller.floating_ball.isVisible())

                    controller._on_selection_cancelled()
                    QCoreApplication.processEvents()
                    self.assertTrue(controller.floating_ball.isVisible())

                    # REGION drag + valid selection keeps ball hidden
                    controller._on_region_mode_requested()
                    controller._on_region_selected(QRect(100, 100, 300, 120))
                    QCoreApplication.processEvents()
                    self.assertFalse(controller.floating_ball.isVisible())

                controller.shutdown_and_quit()
                QCoreApplication.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
