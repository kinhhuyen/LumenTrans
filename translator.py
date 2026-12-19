from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter

from cache_manager import CacheManager, normalize_cache_text
from models import (
    AppConfig,
    BBox,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    SourceLang,
    TextBlock,
    TranslatedBlock,
)
from prompts import build_system_prompt, build_user_payload

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 3.5
LOCAL_OLLAMA_TIMEOUT_SECONDS = 6.0
RETRY_BACKOFF_SECONDS = 0.35
POOL_COOLDOWN_SECONDS = 65.0
OVERLOAD_COOLDOWN_SECONDS = 180.0
MIN_CLOUD_INTERVAL_SECONDS = 0.5
REGION_MIN_CLOUD_INTERVAL_SECONDS = 0.25
OLLAMA_KEEP_ALIVE = "30m"
# HTTP 503 and Timeout MUST NEVER be retried on the same slot (penalized with 180s cooldown instead).
TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 504})
TRANSIENT_NO_429_STATUSES = frozenset({408, 500, 502, 504})

GOOGLE_TRANSLATE_URL = "https://translate.googleapis.com/translate_a/single"
FREE_BATCH_DELIMITER = "\n[[[LUMEN_SPLIT]]]\n"
FREE_BATCH_SPLIT_RE = re.compile(r"\s*\[\[\[\s*LUMEN_SPLIT\s*\]\]\]\s*")
FREE_BATCH_MAX_CHARS = 1200

_GOOGLE_LANG_MAP: dict[SourceLang, str] = {
    SourceLang.ZH: "zh-CN",
    SourceLang.JA: "ja",
    SourceLang.EN: "en",
}

_TEST_SAMPLES: dict[SourceLang, str] = {
    SourceLang.ZH: "你好，世界",
    SourceLang.JA: "こんにちは",
    SourceLang.EN: "Hello world",
}

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL,
)


class TranslationBackendError(RuntimeError):
    """Raised when a translation backend request fails or returns invalid data."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.is_timeout = bool(is_timeout)


def _extract_json_value(raw_text: str) -> Any:
    """Parse JSON from raw LLM output, stripping markdown fences and stray prose."""
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        raise ValueError("Empty LLM response")

    fenced = _CODE_FENCE_RE.match(cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Look for a markdown code block embedded inside surrounding prose.
    inner_fence = re.search(r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```", cleaned, re.DOTALL)
    if inner_fence:
        candidate = inner_fence.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            cleaned = candidate

    # Scan for the first valid JSON object or array via raw_decode.
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(cleaned[idx:])
                return value
            except json.JSONDecodeError:
                continue

    raise ValueError("Could not extract valid JSON from LLM response")


def parse_llm_translations(raw_text: str, expected_ids: set[int] | None = None) -> dict[int, str]:
    """Extract {id: translated_text} from raw LLM JSON response resiliently."""
    parsed = _extract_json_value(raw_text)
    results: dict[int, str] = {}

    items: Any = None
    if isinstance(parsed, dict):
        for key in ("translations", "items", "results", "data"):
            if isinstance(parsed.get(key), list):
                items = parsed[key]
                break
        if items is None:
            # Handle direct {"0": "translated", "1": "..."} mapping.
            for raw_id, val in parsed.items():
                try:
                    item_id = int(str(raw_id).strip())
                except (TypeError, ValueError):
                    continue
                if isinstance(val, str):
                    text_val = val.strip()
                    if text_val and (expected_ids is None or item_id in expected_ids):
                        results[item_id] = text_val
    elif isinstance(parsed, list):
        items = parsed

    if isinstance(items, list):
        for entry in items:
            if not isinstance(entry, dict):
                continue
            raw_id = entry.get("id")
            if raw_id is None:
                continue
            try:
                item_id = int(str(raw_id).strip())
            except (TypeError, ValueError):
                continue
            if expected_ids is not None and item_id not in expected_ids:
                continue

            text_val = ""
            for field_name in ("text", "translation", "translated_text", "vi"):
                candidate = entry.get(field_name)
                if isinstance(candidate, str) and candidate.strip():
                    text_val = candidate.strip()
                    break
            if text_val:
                results[item_id] = text_val

    return results


def _extract_error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or err.get("status")
                if msg:
                    return str(msg).strip()
            elif isinstance(err, str) and err.strip():
                return err.strip()
            msg = payload.get("message") or payload.get("detail")
            if msg:
                return str(msg).strip()
    except ValueError:
        pass
    text = (response.text or "").strip()
    if len(text) > 200:
        text = text[:200] + "..."
    return text or f"HTTP {response.status_code}"


def _friendly_openai_vendor(base_url: str) -> str:
    lower = (base_url or "").lower()
    if "groq.com" in lower:
        return "Groq"
    if "deepseek.com" in lower:
        return "DeepSeek"
    if "localhost" in lower or "127.0.0.1" in lower or "0.0.0.0" in lower:
        return "Ollama Local"
    if "openrouter.ai" in lower:
        return "OpenRouter"
    if "openai.com" in lower:
        return "OpenAI"
    return "OpenAI API"


class SmartTranslator:
    """Batch translator with multi-key/model round-robin pool, 429 cooldowns, Ollama local mode, and caching."""

    def __init__(
        self,
        config: AppConfig,
        cache: CacheManager | None = None,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        cooldown_seconds: float = POOL_COOLDOWN_SECONDS,
        overload_cooldown_seconds: float = OVERLOAD_COOLDOWN_SECONDS,
        min_cloud_interval: float = MIN_CLOUD_INTERVAL_SECONDS,
        region_min_cloud_interval: float = REGION_MIN_CLOUD_INTERVAL_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._pool_lock = threading.Lock()
        self.config = config
        self.cache = cache if cache is not None else CacheManager()
        self.timeout = float(timeout)
        self.cooldown_seconds = float(cooldown_seconds)
        self.overload_cooldown_seconds = float(overload_cooldown_seconds)
        self.min_cloud_interval = max(0.0, float(min_cloud_interval))
        self.region_min_cloud_interval = max(0.0, float(region_min_cloud_interval))
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._session = requests.Session()
        pool_adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10)
        self._session.mount("https://", pool_adapter)
        self._session.mount("http://", pool_adapter)
        self._session.headers.update({"Connection": "keep-alive"})

        # Round-robin & per-(provider, key, model) cooldown state
        self._rr_index: int = 0
        self._cooldowns: dict[tuple[str, str, str], float] = {}

        # Daily telemetry for FloatingBall tooltip
        self._request_day: str = time.strftime("%Y-%m-%d")
        self._requests_today: int = 0
        self._last_source_label: str = self._describe_configured_source(config)

    # ------------------------------------------------------------------
    # Config & Telemetry
    # ------------------------------------------------------------------

    def update_config(self, config: AppConfig) -> None:
        with self._lock:
            prev = self.config
            self.config = config

        creds_changed = (
            prev.provider != config.provider
            or prev.api_key != config.api_key
            or prev.api_base_url != config.api_base_url
            or prev.model_name != config.model_name
        )
        with self._pool_lock:
            if creds_changed:
                self._cooldowns.clear()
                self._rr_index = 0
            self._last_source_label = self._describe_configured_source(config)

    def _get_config(self) -> AppConfig:
        with self._lock:
            return self.config

    def clear_cooldowns(self) -> None:
        with self._pool_lock:
            self._cooldowns.clear()

    def _describe_configured_source(self, cfg: AppConfig) -> str:
        if cfg.use_local_mode:
            model = cfg.local_ollama_model or DEFAULT_OLLAMA_MODEL
            return f"Ollama Local ({model})"
        eff = cfg.effective_provider()
        if eff == "gemini":
            keys = cfg.get_api_keys()
            models = cfg.get_model_names()
            m0 = models[0] if models else DEFAULT_GEMINI_MODEL
            suffix = f" • {len(keys)} key" if len(keys) > 1 else ""
            return f"Gemini ({m0}{suffix})"
        if eff == "openai_compat":
            vendor = _friendly_openai_vendor(cfg.api_base_url)
            keys = cfg.get_api_keys()
            models = cfg.get_model_names()
            m0 = models[0] if models else "llama-3.3-70b-versatile"
            suffix = f" • {len(keys)} key" if len(keys) > 1 else ""
            return f"{vendor} ({m0}{suffix})"
        return "Google Dịch (Fallback)"

    def _format_pool_entry_label(
        self,
        cfg: AppConfig,
        provider: str,
        api_key: str,
        model: str,
    ) -> str:
        keys = cfg.get_api_keys()
        key_suffix = ""
        if len(keys) > 1 and api_key in keys:
            key_idx = keys.index(api_key) + 1
            key_suffix = f" • Key #{key_idx}/{len(keys)}"

        if provider == "gemini":
            return f"Gemini ({model}{key_suffix})"
        vendor = _friendly_openai_vendor(cfg.api_base_url)
        return f"{vendor} ({model}{key_suffix})"

    def _record_request(self, source_label: str) -> None:
        today = time.strftime("%Y-%m-%d")
        with self._pool_lock:
            if today != self._request_day:
                self._request_day = today
                self._requests_today = 0
            self._requests_today += 1
            self._last_source_label = source_label

    def _set_source_label(self, source_label: str) -> None:
        with self._pool_lock:
            self._last_source_label = source_label

    def get_active_source_label(self) -> str:
        with self._pool_lock:
            return self._last_source_label

    def get_runtime_stats(self) -> dict[str, Any]:
        cfg = self._get_config()
        now = self._clock()
        today = time.strftime("%Y-%m-%d")
        with self._pool_lock:
            if today != self._request_day:
                self._request_day = today
                self._requests_today = 0
            expired = [k for k, until in self._cooldowns.items() if now >= until]
            for k in expired:
                del self._cooldowns[k]
            active_cooldowns = len(self._cooldowns)
            source_label = self._last_source_label or self._describe_configured_source(cfg)
            requests_today = self._requests_today
        pool = self._build_cloud_pool(cfg)
        return {
            "source_label": source_label,
            "requests_today": requests_today,
            "active_cooldowns": active_cooldowns,
            "pool_size": len(pool),
            "is_local": cfg.is_local_effective(),
        }

    def has_uncached_blocks(
        self,
        blocks: list[TextBlock],
        source_lang: SourceLang | None = None,
    ) -> bool:
        """Return True if at least one non-empty block is missing from cache."""
        if not blocks:
            return False
        cfg = self._get_config()
        lang = SourceLang.from_value(source_lang) if source_lang is not None else cfg.source_lang
        style = cfg.style_preset
        for block in blocks:
            norm = normalize_cache_text(block.text)
            if not norm:
                continue
            if self.cache is None:
                return True
            if self.cache.get(lang, style, block.text) is None:
                return True
        return False

    def split_cached_blocks(
        self,
        blocks: list[TextBlock],
        source_lang: SourceLang | None = None,
    ) -> tuple[dict[int, TranslatedBlock], list[TextBlock]]:
        """Partition blocks into already-cached TranslatedBlocks (by id) and uncached TextBlocks."""
        cached_map: dict[int, TranslatedBlock] = {}
        uncached: list[TextBlock] = []
        if not blocks:
            return (cached_map, uncached)

        cfg = self._get_config()
        lang = SourceLang.from_value(source_lang) if source_lang is not None else cfg.source_lang
        style = cfg.style_preset

        for block in blocks:
            norm = normalize_cache_text(block.text)
            if not norm:
                cached_map[block.id] = TranslatedBlock(
                    id=block.id,
                    original_text=block.text,
                    translated_text=block.text,
                    bbox=block.bbox,
                    bg_color=block.bg_color,
                    fg_color=block.fg_color,
                    line_count=block.line_count,
                )
                continue

            hit = self.cache.get(lang, style, block.text) if self.cache is not None else None
            if hit is not None:
                cached_map[block.id] = TranslatedBlock(
                    id=block.id,
                    original_text=block.text,
                    translated_text=hit,
                    bbox=block.bbox,
                    bg_color=block.bg_color,
                    fg_color=block.fg_color,
                    line_count=block.line_count,
                )
            else:
                uncached.append(block)

        return (cached_map, uncached)

    # ------------------------------------------------------------------
    # Provider & Key Pool Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_cloud_pool(cfg: AppConfig) -> list[tuple[str, str, str]]:
        """Build ordered list of (provider, api_key, model_name) pairs for round-robin rotation."""
        if cfg.provider == "gemini":
            keys = cfg.get_api_keys()
            models = cfg.get_model_names()
            if not keys or not models:
                return []
            # Rotate across all keys for primary model first, then fallback models.
            return [("gemini", key, model) for model in models for key in keys]

        if cfg.provider == "openai_compat":
            keys = cfg.get_api_keys()
            if not keys and cfg.is_local_openai_endpoint():
                keys = [""]
            models = cfg.get_model_names()
            if not keys or not models:
                return []
            return [("openai_compat", key, model) for model in models for key in keys]

        return []

    def _select_available_candidates(
        self,
        pool: list[tuple[str, str, str]],
    ) -> list[tuple[str, str, str]]:
        """Return non-cooling (provider, key, model) entries starting at the next round-robin slot."""
        if not pool:
            return []
        now = self._clock()
        with self._pool_lock:
            expired = [entry for entry, until in self._cooldowns.items() if now >= until]
            for entry in expired:
                del self._cooldowns[entry]

            start = self._rr_index % len(pool)
            self._rr_index = (self._rr_index + 1) % len(pool)

            ordered: list[tuple[str, str, str]] = []
            for offset in range(len(pool)):
                entry = pool[(start + offset) % len(pool)]
                if entry not in self._cooldowns:
                    ordered.append(entry)
            return ordered

    def _mark_cooldown(self, entry: tuple[str, str, str], seconds: float | None = None) -> None:
        duration = self.cooldown_seconds if seconds is None else float(seconds)
        until = self._clock() + max(1.0, duration)
        with self._pool_lock:
            self._cooldowns[entry] = until

    def is_in_cooldown(self, provider: str, api_key: str, model: str) -> bool:
        now = self._clock()
        entry = (provider, api_key, model)
        with self._pool_lock:
            until = self._cooldowns.get(entry)
            if until is None:
                return False
            if now >= until:
                del self._cooldowns[entry]
                return False
            return True

    def cooldown_remaining(self, provider: str, api_key: str, model: str) -> float:
        """Return remaining cooldown seconds for a (provider, api_key, model) slot (0.0 if ready)."""
        now = self._clock()
        entry = (provider, api_key, model)
        with self._pool_lock:
            until = self._cooldowns.get(entry)
            if until is None:
                return 0.0
            remaining = until - now
            if remaining <= 0.0:
                del self._cooldowns[entry]
                return 0.0
            return float(remaining)

    # ------------------------------------------------------------------
    # HTTP Layer
    # ------------------------------------------------------------------

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        retries: int = 1,
        retry_429: bool = True,
        **kwargs: Any,
    ) -> requests.Response:
        kwargs.setdefault("timeout", self.timeout)
        transient = TRANSIENT_HTTP_STATUSES if retry_429 else TRANSIENT_NO_429_STATUSES
        last_exc: Exception | None = None

        for attempt in range(retries + 1):
            try:
                response = self._session.request(method, url, **kwargs)
            except (requests.ReadTimeout, requests.ConnectTimeout, requests.Timeout) as exc:
                # NEVER retry the same slot on ReadTimeout / ConnectTimeout.
                raise TranslationBackendError(
                    f"Hết thời gian chờ kết nối: {exc}",
                    is_timeout=True,
                ) from exc
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(RETRY_BACKOFF_SECONDS)
                    continue
                raise TranslationBackendError(f"Lỗi mạng: {exc}") from exc

            # NEVER retry HTTP 503 on the same slot.
            if response.status_code == 503:
                return response

            if response.status_code in transient and attempt < retries:
                time.sleep(RETRY_BACKOFF_SECONDS)
                continue

            return response

        raise TranslationBackendError(f"Lỗi mạng: {last_exc}")

    def _translate_via_gemini(
        self,
        blocks: list[TextBlock],
        source_lang: SourceLang,
        cfg: AppConfig,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        retry_429: bool = True,
        retries: int = 1,
    ) -> dict[int, str]:
        resolved_key = (api_key if api_key is not None else (cfg.get_api_keys()[0] if cfg.get_api_keys() else "")).strip()
        if not resolved_key:
            raise TranslationBackendError("Thiếu Gemini API Key.")

        model = (
            model_name
            if model_name is not None
            else (cfg.get_model_names()[0] if cfg.get_model_names() else DEFAULT_GEMINI_MODEL)
        ).strip()
        if model.startswith("models/"):
            model = model[len("models/") :]

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        system_prompt = build_system_prompt(source_lang, cfg.style_preset)
        user_payload = build_user_payload(blocks)

        body = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_payload}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.2,
            },
        }

        response = self._request_with_retry(
            "POST",
            url,
            retries=retries,
            retry_429=retry_429,
            params={"key": resolved_key},
            json=body,
            headers={"Content-Type": "application/json"},
        )

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise TranslationBackendError(
                f"Gemini HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise TranslationBackendError("Gemini trả về phản hồi không phải JSON.") from exc

        candidates = data.get("candidates") if isinstance(data, dict) else None
        if not candidates or not isinstance(candidates, list):
            raise TranslationBackendError("Gemini không trả về nội dung dịch.")

        content = candidates[0].get("content", {}) if isinstance(candidates[0], dict) else {}
        parts = content.get("parts", []) if isinstance(content, dict) else []

        text_chunks: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                continue
            part_text = part.get("text")
            if isinstance(part_text, str) and part_text:
                text_chunks.append(part_text)

        raw_text = "\n".join(text_chunks).strip()
        if not raw_text:
            raise TranslationBackendError("Gemini trả về văn bản rỗng.")

        expected_ids = {b.id for b in blocks}
        try:
            parsed = parse_llm_translations(raw_text, expected_ids=expected_ids)
        except ValueError as exc:
            raise TranslationBackendError(f"Không thể phân tích JSON từ Gemini: {exc}") from exc

        if not parsed:
            raise TranslationBackendError("Gemini không trả về bản dịch khớp ID yêu cầu.")
        return parsed

    def _translate_via_openai_compat(
        self,
        blocks: list[TextBlock],
        source_lang: SourceLang,
        cfg: AppConfig,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        retry_429: bool = True,
        retries: int = 1,
        timeout: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[int, str]:
        base = (base_url if base_url is not None else (cfg.api_base_url or "https://api.openai.com/v1")).strip().rstrip("/")
        if base.endswith("/chat/completions"):
            url = base
        else:
            url = f"{base}/chat/completions"

        resolved_key = (
            api_key
            if api_key is not None
            else (cfg.get_api_keys()[0] if cfg.get_api_keys() else "")
        ).strip()

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        resolved_model = (
            model_name
            if model_name is not None
            else (cfg.get_model_names()[0] if cfg.get_model_names() else "gpt-4o-mini")
        ).strip()

        system_prompt = build_system_prompt(source_lang, cfg.style_preset)
        user_payload = build_user_payload(blocks)

        body: dict[str, Any] = {
            "model": resolved_model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
        }
        if extra_body:
            body.update(extra_body)

        req_kwargs: dict[str, Any] = {"headers": headers, "json": body}
        if timeout is not None:
            req_kwargs["timeout"] = float(timeout)

        response = self._request_with_retry(
            "POST",
            url,
            retries=retries,
            retry_429=retry_429,
            **req_kwargs,
        )

        # Fallback cleanly if endpoint rejects OpenAI JSON mode (HTTP 400).
        if response.status_code == 400:
            body_no_format = dict(body)
            body_no_format.pop("response_format", None)
            req_kwargs_no_fmt = dict(req_kwargs)
            req_kwargs_no_fmt["json"] = body_no_format
            response = self._request_with_retry(
                "POST",
                url,
                retries=retries,
                retry_429=retry_429,
                **req_kwargs_no_fmt,
            )

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise TranslationBackendError(
                f"API HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise TranslationBackendError("API trả về phản hồi không phải JSON.") from exc

        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices or not isinstance(choices, list):
            raise TranslationBackendError("API không trả về lựa chọn nào (choices rỗng).")

        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = message.get("content", "") if isinstance(message, dict) else ""

        if isinstance(content, list):
            raw_text = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("text")
            ).strip()
        else:
            raw_text = str(content or "").strip()

        if not raw_text:
            raise TranslationBackendError("API trả về nội dung rỗng.")

        expected_ids = {b.id for b in blocks}
        try:
            parsed = parse_llm_translations(raw_text, expected_ids=expected_ids)
        except ValueError as exc:
            raise TranslationBackendError(f"Không thể phân tích JSON từ API: {exc}") from exc

        if not parsed:
            raise TranslationBackendError("API không trả về bản dịch khớp ID yêu cầu.")
        return parsed

    def _translate_via_local_ollama(
        self,
        blocks: list[TextBlock],
        source_lang: SourceLang,
        cfg: AppConfig,
    ) -> dict[int, str]:
        ollama_url = (cfg.local_ollama_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
        ollama_model = (cfg.local_ollama_model or DEFAULT_OLLAMA_MODEL).strip()
        input_chars = sum(len(b.text) for b in blocks)
        max_tokens = max(96, min(1024, int(input_chars * 2.2) + 48 * max(1, len(blocks))))
        result = self._translate_via_openai_compat(
            blocks,
            source_lang,
            cfg,
            api_key="",
            model_name=ollama_model,
            base_url=ollama_url,
            retry_429=False,
            retries=0,
            timeout=LOCAL_OLLAMA_TIMEOUT_SECONDS,
            extra_body={
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "max_tokens": max_tokens,
            },
        )
        self._record_request(f"Ollama Local ({ollama_model})")
        return result

    def _translate_via_cloud_pool(
        self,
        blocks: list[TextBlock],
        source_lang: SourceLang,
        cfg: AppConfig,
    ) -> tuple[dict[int, str], bool]:
        """Try all non-cooling (provider, key, model) candidates in round-robin order.

        Returns ``(translations_dict, any_cooling)``.
        """
        pool = self._build_cloud_pool(cfg)
        if not pool:
            return ({}, False)

        candidates = self._select_available_candidates(pool)
        if not candidates:
            logger.info("All %d cloud (key, model) slots are currently in 65s cooldown.", len(pool))
            return ({}, True)

        for entry in candidates:
            prov, key, model = entry
            try:
                if prov == "gemini":
                    res = self._translate_via_gemini(
                        blocks,
                        source_lang,
                        cfg,
                        api_key=key,
                        model_name=model,
                        retry_429=False,
                        retries=0,
                    )
                else:
                    res = self._translate_via_openai_compat(
                        blocks,
                        source_lang,
                        cfg,
                        api_key=key,
                        model_name=model,
                        base_url=cfg.api_base_url,
                        retry_429=False,
                        retries=0,
                    )
                label = self._format_pool_entry_label(cfg, prov, key, model)
                self._record_request(label)
                return (res, False)
            except TranslationBackendError as exc:
                if exc.is_timeout or exc.status_code == 503:
                    self._mark_cooldown(entry, self.overload_cooldown_seconds)
                    reason = "Timeout" if exc.is_timeout else "HTTP 503"
                    logger.warning(
                        "%s on %s (%s) — cooling down this slot for %.0fs and rotating to next slot.",
                        reason,
                        prov,
                        model,
                        self.overload_cooldown_seconds,
                    )
                    continue
                if exc.status_code == 429:
                    self._mark_cooldown(entry, self.cooldown_seconds)
                    logger.warning(
                        "HTTP 429 on %s (%s) — cooling down this slot for %.0fs and rotating to next slot.",
                        prov,
                        model,
                        self.cooldown_seconds,
                    )
                    continue
                if exc.status_code in (401, 403, 404):
                    self._mark_cooldown(entry, self.cooldown_seconds)
                    logger.warning(
                        "HTTP %s on %s (%s) — cooling down slot and trying next: %s",
                        exc.status_code,
                        prov,
                        model,
                        exc,
                    )
                    continue
                logger.warning("Cloud slot %s (%s) failed: %s — trying next slot.", prov, model, exc)
            except Exception as exc:
                logger.warning("Unexpected error on cloud slot %s (%s): %s", prov, model, exc)

        # Check if all slots are now cooling down
        any_cooling = any(self.is_in_cooldown(p, k, m) for p, k, m in pool)
        return ({}, any_cooling)

    def _google_translate_single_query(self, text: str, source_lang: SourceLang) -> str:
        sl = _GOOGLE_LANG_MAP.get(SourceLang.from_value(source_lang), "auto")
        params = {
            "client": "gtx",
            "sl": sl,
            "tl": "vi",
            "dt": "t",
            "q": text,
        }
        response = self._request_with_retry("GET", GOOGLE_TRANSLATE_URL, params=params)
        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise TranslationBackendError(
                f"Google Translate HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise TranslationBackendError("Google Translate trả về dữ liệu không hợp lệ.") from exc

        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            raise TranslationBackendError("Google Translate không trả về bản dịch.")

        segments: list[str] = []
        for seg in data[0]:
            if isinstance(seg, list) and seg and isinstance(seg[0], str):
                segments.append(seg[0])

        translated = "".join(segments).strip()
        if not translated:
            raise TranslationBackendError("Google Translate trả về bản dịch rỗng.")
        return translated

    def _translate_via_free_fallback(
        self,
        blocks: list[TextBlock],
        source_lang: SourceLang,
    ) -> dict[int, str]:
        if not blocks:
            return {}

        results: dict[int, str] = {}

        # Chunk into URL-safe batches for GET requests.
        chunks: list[list[TextBlock]] = []
        current_chunk: list[TextBlock] = []
        current_len = 0
        for block in blocks:
            piece_len = len(block.text) + len(FREE_BATCH_DELIMITER)
            if current_chunk and current_len + piece_len > FREE_BATCH_MAX_CHARS:
                chunks.append(current_chunk)
                current_chunk = [block]
                current_len = len(block.text)
            else:
                current_chunk.append(block)
                current_len += piece_len
        if current_chunk:
            chunks.append(current_chunk)

        for chunk in chunks:
            if len(chunk) == 1:
                blk = chunk[0]
                translated = self._google_translate_single_query(blk.text, source_lang)
                if translated:
                    results[blk.id] = translated
                continue

            joined = FREE_BATCH_DELIMITER.join(b.text for b in chunk)
            batch_output = self._google_translate_single_query(joined, source_lang)
            parts = FREE_BATCH_SPLIT_RE.split(batch_output)

            if len(parts) == len(chunk) and all(p.strip() for p in parts):
                for blk, part in zip(chunk, parts):
                    results[blk.id] = part.strip()
            else:
                # Graceful per-item fallback if Google altered the delimiter count.
                for blk in chunk:
                    try:
                        translated = self._google_translate_single_query(blk.text, source_lang)
                        if translated:
                            results[blk.id] = translated
                    except TranslationBackendError as exc:
                        logger.warning("Free fallback failed for block %s: %s", blk.id, exc)

        return results

    def translate_blocks(
        self,
        blocks: list[TextBlock],
        source_lang: SourceLang | None = None,
    ) -> list[TranslatedBlock]:
        if not blocks:
            return []

        cfg = self._get_config()
        lang = SourceLang.from_value(source_lang) if source_lang is not None else cfg.source_lang
        style = cfg.style_preset

        resolved: dict[int, str] = {}
        # Deduplicate identical normalized texts in the same batch to save tokens.
        unique_miss_blocks: list[TextBlock] = []
        norm_to_rep_id: dict[str, int] = {}
        miss_block_norm: dict[int, str] = {}

        for block in blocks:
            norm = normalize_cache_text(block.text)
            if not norm:
                resolved[block.id] = block.text
                continue

            cached = self.cache.get(lang, style, block.text) if self.cache is not None else None
            if cached is not None:
                resolved[block.id] = cached
                continue

            miss_block_norm[block.id] = norm
            if norm not in norm_to_rep_id:
                norm_to_rep_id[norm] = block.id
                unique_miss_blocks.append(block)

        if unique_miss_blocks:
            batch_results: dict[int, str] = {}
            any_cloud_cooling = False

            if cfg.use_local_mode:
                try:
                    batch_results = self._translate_via_local_ollama(unique_miss_blocks, lang, cfg)
                except Exception as exc:
                    logger.warning("Ollama local translation failed, trying cloud/free fallback: %s", exc)
                    if cfg.provider in ("gemini", "openai_compat") and (
                        cfg.get_api_keys() or cfg.is_local_openai_endpoint()
                    ):
                        batch_results, any_cloud_cooling = self._translate_via_cloud_pool(
                            unique_miss_blocks,
                            lang,
                            cfg,
                        )
            elif cfg.effective_provider() in ("gemini", "openai_compat"):
                batch_results, any_cloud_cooling = self._translate_via_cloud_pool(
                    unique_miss_blocks,
                    lang,
                    cfg,
                )

            # Fallback for full failure, free_fallback mode, all keys cooling down, or partially omitted IDs.
            missing_blocks = [b for b in unique_miss_blocks if not batch_results.get(b.id)]
            if missing_blocks:
                try:
                    fallback_results = self._translate_via_free_fallback(missing_blocks, lang)
                    if fallback_results:
                        batch_results.update(fallback_results)
                        if not any(b.id in batch_results for b in unique_miss_blocks if b not in missing_blocks):
                            fallback_label = (
                                "Google Dịch (Chờ AI hồi quota)"
                                if any_cloud_cooling
                                else "Google Dịch (Fallback)"
                            )
                            self._record_request(fallback_label)
                except Exception as exc:
                    logger.warning("Free fallback translation failed: %s", exc)

            # Persist valid non-empty translations into cache and map back to all duplicates.
            norm_to_translated: dict[str, str] = {}
            for rep_block in unique_miss_blocks:
                translated = str(batch_results.get(rep_block.id, "")).strip()
                if translated:
                    norm = normalize_cache_text(rep_block.text)
                    norm_to_translated[norm] = translated
                    if self.cache is not None:
                        self.cache.set(lang, style, rep_block.text, translated)

            for block in blocks:
                if block.id in resolved:
                    continue
                norm = miss_block_norm.get(block.id, "")
                translated = norm_to_translated.get(norm)
                resolved[block.id] = translated if translated else block.text

        output: list[TranslatedBlock] = []
        for block in blocks:
            output.append(
                TranslatedBlock(
                    id=block.id,
                    original_text=block.text,
                    translated_text=resolved.get(block.id, block.text),
                    bbox=block.bbox,
                    bg_color=block.bg_color,
                    fg_color=block.fg_color,
                    line_count=block.line_count,
                )
            )
        return output

    # Convenient alias matching pipeline/user terminology
    translate = translate_blocks

    def test_connection(self, config: AppConfig | None = None) -> tuple[bool, str]:
        """Test translation connectivity for the Settings UI and return (ok, Vietnamese message)."""
        cfg = config if config is not None else self._get_config()
        lang = SourceLang.from_value(cfg.source_lang)
        sample_text = _TEST_SAMPLES.get(lang, "Hello world")
        sample_block = TextBlock(id=0, text=sample_text, bbox=BBox(0, 0, 100, 30))

        if cfg.use_local_mode:
            ollama_model = cfg.local_ollama_model or DEFAULT_OLLAMA_MODEL
            try:
                res = self._translate_via_local_ollama([sample_block], lang, cfg)
                translated = res.get(0, "").strip()
                if translated:
                    return (
                        True,
                        f"Kết nối Ollama Local ({ollama_model}) thành công: '{sample_text}' → '{translated}'",
                    )
                return (False, "Ollama Local không trả về bản dịch hợp lệ.")
            except TranslationBackendError as exc:
                return (
                    False,
                    f"Không kết nối được Ollama Local ({cfg.local_ollama_url}): {exc}. "
                    f"Hãy đảm bảo Ollama đang chạy và đã kéo model '{ollama_model}'.",
                )
            except Exception as exc:
                return (False, f"Lỗi khi kiểm tra Ollama Local: {exc}")

        if cfg.provider == "gemini":
            keys = cfg.get_api_keys()
            models = cfg.get_model_names()
            if not keys:
                return (False, "Chưa nhập Gemini API Key.")
            last_err: Exception | None = None
            for idx, key in enumerate(keys, start=1):
                for model in models:
                    try:
                        res = self._translate_via_gemini(
                            [sample_block],
                            lang,
                            cfg,
                            api_key=key,
                            model_name=model,
                            retry_429=False,
                            retries=0,
                        )
                        translated = res.get(0, "").strip()
                        if translated:
                            pool_note = f" ({len(keys)} key, {len(models)} model)" if (len(keys) > 1 or len(models) > 1) else ""
                            return (
                                True,
                                f"Kết nối Gemini ({model} • Key #{idx}{pool_note}) thành công: '{sample_text}' → '{translated}'",
                            )
                    except TranslationBackendError as exc:
                        last_err = exc
                        continue
                    except Exception as exc:
                        last_err = exc
                        continue
            if isinstance(last_err, TranslationBackendError):
                return (False, self._format_vietnamese_error("Gemini", last_err))
            return (False, f"Lỗi khi kiểm tra Gemini: {last_err or 'Không nhận được phản hồi'}")

        if cfg.provider == "openai_compat":
            if not cfg.has_llm_credentials():
                return (
                    False,
                    "Chưa nhập API Key (chỉ bỏ trống được với endpoint local như localhost / 127.0.0.1).",
                )
            keys = cfg.get_api_keys() or [""]
            models = cfg.get_model_names()
            vendor = _friendly_openai_vendor(cfg.api_base_url)
            last_err = None
            for idx, key in enumerate(keys, start=1):
                for model in models:
                    try:
                        res = self._translate_via_openai_compat(
                            [sample_block],
                            lang,
                            cfg,
                            api_key=key,
                            model_name=model,
                            base_url=cfg.api_base_url,
                            retry_429=False,
                            retries=0,
                        )
                        translated = res.get(0, "").strip()
                        if translated:
                            pool_note = f" ({len(keys)} key)" if len(keys) > 1 else ""
                            return (
                                True,
                                f"Kết nối {vendor} ({model}{pool_note}) thành công: '{sample_text}' → '{translated}'",
                            )
                    except TranslationBackendError as exc:
                        last_err = exc
                        continue
                    except Exception as exc:
                        last_err = exc
                        continue
            if isinstance(last_err, TranslationBackendError):
                return (False, self._format_vietnamese_error(vendor, last_err))
            return (False, f"Lỗi khi kiểm tra {vendor}: {last_err or 'Không nhận được phản hồi'}")

        # free_fallback
        try:
            res = self._translate_via_free_fallback([sample_block], lang)
            translated = res.get(0, "").strip()
            if translated:
                return (
                    True,
                    f"Kết nối dịch miễn phí thành công: '{sample_text}' → '{translated}'",
                )
            return (False, "Dịch miễn phí không trả về kết quả.")
        except TranslationBackendError as exc:
            return (False, self._format_vietnamese_error("Dịch miễn phí", exc))
        except Exception as exc:
            return (False, f"Lỗi không xác định khi kiểm tra dịch miễn phí: {exc}")

    @staticmethod
    def _format_vietnamese_error(provider_label: str, exc: TranslationBackendError) -> str:
        code = exc.status_code
        if code in (401, 403):
            return f"Xác thực {provider_label} thất bại (HTTP {code}). Vui lòng kiểm tra lại API Key."
        if code == 404:
            return f"Không tìm thấy model hoặc endpoint {provider_label} (HTTP 404). Kiểm tra lại Model / Base URL."
        if code == 429:
            return f"{provider_label} đã vượt giới hạn tốc độ hoặc hết hạn mức (HTTP 429)."
        if code and code >= 500:
            return f"Máy chủ {provider_label} đang gặp sự cố (HTTP {code}). Hãy thử lại sau."
        return f"Lỗi kết nối {provider_label}: {exc}"
