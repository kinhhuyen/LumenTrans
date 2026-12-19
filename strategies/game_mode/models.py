from __future__ import annotations

from dataclasses import dataclass, field

from models import BBox


@dataclass
class GameHUDBlock:
    """HUD text block for Game Mode (single-line HUD or multi-line tooltip paragraph)."""

    id: int
    original_text: str
    translated_text: str
    bbox: BBox
    bg_color: tuple[int, int, int] = (20, 24, 32)
    fg_color: tuple[int, int, int] = (248, 250, 252)
    align: str = "left"  # "left" | "right" | "center"
    expand_dir: str = "right"  # "right" | "left" | "none"
    max_expand_left_px: int = 0  # physical px available to expand leftward without hitting obstacles
    max_expand_right_px: int = 0  # physical px available to expand rightward without hitting obstacles
    locked_font_px: int | None = None  # logical px preserved across frames by anti-flicker
    stable_key: str = ""
    obstacle_bboxes: list[BBox] = field(default_factory=list)
    is_paragraph: bool = False
    line_count: int = 1
    avg_line_height: int = 0  # physical px average height of individual lines in paragraph
    bg_type: str = "solid_bg"  # "solid_bg" (tooltip/menu panel) | "transparent_hud" (3D world HUD)
    panel_bounds: BBox | None = None  # detected inner bounds of solid dark UI panel (physical px)
