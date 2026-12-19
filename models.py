from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any


class SourceLang(str, Enum):
    ZH = "zh"
    JA = "ja"
    EN = "en"

    @property
    def badge_text(self) -> str:
        mapping = {
            SourceLang.ZH: "中",
            SourceLang.JA: "日",
            SourceLang.EN: "EN",
        }
        return mapping[self]

    @property
    def display_name(self) -> str:
        mapping = {
            SourceLang.ZH: "Trung → Việt",
            SourceLang.JA: "Nhật → Việt",
            SourceLang.EN: "Anh → Việt",
        }
        return mapping[self]

    @classmethod
    def from_value(cls, value: str | "SourceLang") -> "SourceLang":
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        return cls.ZH


class TranslateMode(str, Enum):
    IDLE = "idle"
    REGION = "region"
    FULLSCREEN = "fullscreen"


@dataclass
class BBox:
    """Bounding box in physical screen pixel coordinates (top-left x, y, width w, height h)."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    def to_logical(self, dpr: float) -> tuple[int, int, int, int]:
        """Convert physical pixel coordinates to Qt logical coordinates (x, y, w, h)."""
        scale = dpr if dpr and dpr > 0 else 1.0
        lx = int(round(self.x / scale))
        ly = int(round(self.y / scale))
        lw = max(1, int(round(self.w / scale)))
        lh = max(1, int(round(self.h / scale)))
        return (lx, ly, lw, lh)

    def to_logical_bbox(self, dpr: float) -> "BBox":
        lx, ly, lw, lh = self.to_logical(dpr)
        return BBox(x=lx, y=ly, w=lw, h=lh)

    def offset(self, dx: int, dy: int) -> "BBox":
        return BBox(x=self.x + dx, y=self.y + dy, w=self.w, h=self.h)

    @classmethod
    def from_logical(cls, x: int, y: int, w: int, h: int, dpr: float) -> "BBox":
        scale = dpr if dpr and dpr > 0 else 1.0
        px = int(round(x * scale))
        py = int(round(y * scale))
        pw = max(1, int(round(w * scale)))
        ph = max(1, int(round(h * scale)))
        return cls(x=px, y=py, w=pw, h=ph)

    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> "BBox":
        ix1 = int(round(min(x1, x2)))
        iy1 = int(round(min(y1, y2)))
        ix2 = int(round(max(x1, x2)))
        iy2 = int(round(max(y1, y2)))
        return cls(x=ix1, y=iy1, w=max(1, ix2 - ix1), h=max(1, iy2 - iy1))


@dataclass
class OCRLine:
    text: str
    bbox: BBox
    confidence: float


@dataclass
class TextBlock:
    id: int
    text: str
    bbox: BBox
    bg_color: tuple[int, int, int] = (255, 255, 255)
    fg_color: tuple[int, int, int] = (20, 20, 20)
    line_count: int = 1


@dataclass
class TranslatedBlock:
    id: int
    original_text: str
    translated_text: str
    bbox: BBox
    bg_color: tuple[int, int, int] = (255, 255, 255)
    fg_color: tuple[int, int, int] = (20, 20, 20)
    line_count: int = 1


VALID_PROVIDERS = ("gemini", "openai_compat", "free_fallback")
VALID_STYLE_PRESETS = ("natural", "han_viet_literary", "game_ui")
VALID_TEXT_COLOR_MODES = ("original", "white", "yellow", "cyan", "black")
TEXT_COLOR_RGB_MAP: dict[str, tuple[int, int, int]] = {
    "white": (255, 255, 255),
    "yellow": (255, 224, 102),
    "cyan": (103, 232, 249),
    "black": (17, 24, 39),
}
VALID_REGION_BG_STYLES = ("frosted_dark", "transparent_outline", "match_bg")
VALID_APP_MODES = ("movie", "game")
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"

_POOL_SPLIT_RE = re.compile(r"[\r\n,;]+")


def parse_delimited_items(raw: str) -> list[str]:
    """Parse comma/semicolon/newline-delimited values, stripping blanks and preserving unique order."""
    if not raw:
        return []
    seen: set[str] = set()
    items: list[str] = []
    for part in _POOL_SPLIT_RE.split(str(raw)):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return items


@dataclass
class AppConfig:
    source_lang: SourceLang = SourceLang.ZH
    provider: str = "gemini"
    api_key: str = ""
    api_base_url: str = "https://api.openai.com/v1"
    model_name: str = DEFAULT_GEMINI_MODEL
    style_preset: str = "natural"
    scan_interval_ms: int = 450
    diff_threshold: float = 4.0
    overlay_opacity: int = 245
    local_ollama_url: str = DEFAULT_OLLAMA_URL
    local_ollama_model: str = DEFAULT_OLLAMA_MODEL
    use_local_mode: bool = False
    text_color_mode: str = "original"
    region_bg_style: str = "frosted_dark"
    app_mode: str = "movie"

    def __post_init__(self) -> None:
        self.source_lang = SourceLang.from_value(self.source_lang)
        if self.provider not in VALID_PROVIDERS:
            self.provider = "gemini"
        if self.style_preset not in VALID_STYLE_PRESETS:
            self.style_preset = "natural"
        self.api_key = str(self.api_key or "").strip()
        self.api_base_url = str(self.api_base_url or "https://api.openai.com/v1").strip().rstrip("/")
        self.model_name = str(self.model_name or DEFAULT_GEMINI_MODEL).strip()
        self.scan_interval_ms = max(150, min(5000, int(self.scan_interval_ms)))
        self.diff_threshold = max(0.5, min(50.0, float(self.diff_threshold)))
        self.overlay_opacity = max(120, min(255, int(self.overlay_opacity)))
        self.local_ollama_url = str(self.local_ollama_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
        self.local_ollama_model = str(self.local_ollama_model or DEFAULT_OLLAMA_MODEL).strip()
        self.use_local_mode = bool(self.use_local_mode)
        self.text_color_mode = str(self.text_color_mode or "original").strip().lower()
        if self.text_color_mode not in VALID_TEXT_COLOR_MODES:
            self.text_color_mode = "original"
        self.region_bg_style = str(self.region_bg_style or "frosted_dark").strip().lower()
        if self.region_bg_style not in VALID_REGION_BG_STYLES:
            self.region_bg_style = "frosted_dark"
        self.app_mode = str(self.app_mode or "movie").strip().lower()
        if self.app_mode not in VALID_APP_MODES:
            self.app_mode = "movie"

    def get_api_keys(self) -> list[str]:
        """Return deduplicated list of configured API keys (comma or newline separated)."""
        return parse_delimited_items(self.api_key)

    def get_model_names(self) -> list[str]:
        """Return deduplicated list of configured models (comma or newline separated)."""
        models = parse_delimited_items(self.model_name)
        if models:
            return models
        if self.provider == "gemini":
            return [DEFAULT_GEMINI_MODEL]
        if self.provider == "openai_compat":
            return ["llama-3.3-70b-versatile"]
        return []

    def is_local_openai_endpoint(self) -> bool:
        url = self.api_base_url.lower()
        return (
            "localhost" in url
            or "127.0.0.1" in url
            or "0.0.0.0" in url
        )

    def is_local_effective(self) -> bool:
        """True when active translation targets a local Ollama/OpenAI endpoint with no cloud quota."""
        return self.use_local_mode or (
            self.provider == "openai_compat" and self.is_local_openai_endpoint()
        )

    def has_llm_credentials(self) -> bool:
        if self.use_local_mode:
            return True
        if self.provider == "gemini":
            return bool(self.get_api_keys())
        if self.provider == "openai_compat":
            return bool(self.get_api_keys()) or self.is_local_openai_endpoint()
        return False

    def effective_provider(self) -> str:
        if self.use_local_mode:
            return "ollama_local"
        if self.provider == "free_fallback":
            return "free_fallback"
        if self.has_llm_credentials():
            return self.provider
        return "free_fallback"

    def needs_api_key_notice(self) -> bool:
        """True when user is effectively on free fallback instead of configured AI LLM."""
        return self.effective_provider() == "free_fallback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_lang": self.source_lang.value,
            "provider": self.provider,
            "api_key": self.api_key,
            "api_base_url": self.api_base_url,
            "model_name": self.model_name,
            "style_preset": self.style_preset,
            "scan_interval_ms": self.scan_interval_ms,
            "diff_threshold": self.diff_threshold,
            "overlay_opacity": self.overlay_opacity,
            "local_ollama_url": self.local_ollama_url,
            "local_ollama_model": self.local_ollama_model,
            "use_local_mode": self.use_local_mode,
            "text_color_mode": self.text_color_mode,
            "region_bg_style": self.region_bg_style,
            "app_mode": self.app_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AppConfig":
        if not isinstance(data, dict):
            return cls()
        return cls(
            source_lang=SourceLang.from_value(data.get("source_lang", SourceLang.ZH)),
            provider=data.get("provider", "gemini"),
            api_key=data.get("api_key", ""),
            api_base_url=data.get("api_base_url", "https://api.openai.com/v1"),
            model_name=data.get("model_name", DEFAULT_GEMINI_MODEL),
            style_preset=data.get("style_preset", "natural"),
            scan_interval_ms=data.get("scan_interval_ms", 450),
            diff_threshold=data.get("diff_threshold", 4.0),
            overlay_opacity=data.get("overlay_opacity", 245),
            local_ollama_url=data.get("local_ollama_url", DEFAULT_OLLAMA_URL),
            local_ollama_model=data.get("local_ollama_model", DEFAULT_OLLAMA_MODEL),
            use_local_mode=bool(data.get("use_local_mode", False)),
            text_color_mode=data.get("text_color_mode", "original"),
            region_bg_style=data.get("region_bg_style", "frosted_dark"),
            app_mode=data.get("app_mode", "movie"),
        )
