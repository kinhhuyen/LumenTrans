from __future__ import annotations

from strategies.game_mode.anti_flicker import (
    HUDStabilizer,
    ShortTermHUDCache,
    compute_changed_pixel_ratio,
    compute_mask_iou,
    compute_patch_mad,
    extract_bbox_gray_patch,
    extract_foreground_mask,
)
from strategies.game_mode.color_sampler import (
    classify_block_background,
    detect_panel_bounds,
    sample_hud_edge_colors,
)
from strategies.game_mode.hud_merger import HUDLineGroup, is_gamepad_or_button_icon, merge_hud_lines
from strategies.game_mode.models import GameHUDBlock
from strategies.game_mode.overlay import (
    GameOverlayCanvas,
    compute_hud_font_and_rect,
    compute_paragraph_font_and_rect,
)
from strategies.game_mode.pipeline import (
    GAME_FULLSCREEN_MAX_OCR_WIDTH,
    GAME_SNAPSHOT_MAX_OCR_WIDTH,
    GameTranslationPipeline,
    filter_game_short_noise_lines,
)

__all__ = [
    "GAME_FULLSCREEN_MAX_OCR_WIDTH",
    "GAME_SNAPSHOT_MAX_OCR_WIDTH",
    "GameHUDBlock",
    "GameOverlayCanvas",
    "GameTranslationPipeline",
    "HUDLineGroup",
    "HUDStabilizer",
    "ShortTermHUDCache",
    "classify_block_background",
    "compute_changed_pixel_ratio",
    "compute_hud_font_and_rect",
    "compute_mask_iou",
    "compute_paragraph_font_and_rect",
    "compute_patch_mad",
    "detect_panel_bounds",
    "extract_bbox_gray_patch",
    "extract_foreground_mask",
    "filter_game_short_noise_lines",
    "is_gamepad_or_button_icon",
    "merge_hud_lines",
    "sample_hud_edge_colors",
]
