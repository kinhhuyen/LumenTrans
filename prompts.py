from __future__ import annotations

import json

from models import SourceLang, TextBlock, VALID_STYLE_PRESETS

_LANGUAGE_GUIDELINES: dict[SourceLang, str] = {
    SourceLang.ZH: (
        "ZH->VI: Tự động phân biệt ngữ cảnh — dùng Hán-Việt mượt mà, giàu khí chất cho cổ trang/tu tiên/thành ngữ/chiêu thức game; "
        "dùng khẩu ngữ tiếng Việt tự nhiên cho phim hiện đại và hội thoại đời thường."
    ),
    SourceLang.EN: (
        "EN->VI: Chuyển ngữ thoát ý theo sắc thái phim/game (xưng hô chuẩn ngữ cảnh, câu thoại gọn sắc, "
        "tránh lối dịch cứng kiểu 'điều này làm cho...'; giữ thuật ngữ game/CNTT quen thuộc như HP, MP, Buff, FPS, API nếu tự nhiên hơn)."
    ),
    SourceLang.JA: (
        "JA->VI: Dịch tự nhiên theo ngữ cảnh anime/game/phim, bỏ các tiểu từ thừa khi sang tiếng Việt, "
        "giữ đúng sắc thái cảm xúc, mức độ lịch sự và cách xưng hô giữa nhân vật."
    ),
}

_STYLE_GUIDELINES: dict[str, str] = {
    "natural": "Văn phong: Tự nhiên, đời thường, trôi chảy.",
    "han_viet_literary": "Văn phong: Cổ trang/văn học, ưu tiên Hán-Việt tinh tế, trang nhã và sắc sảo.",
    "game_ui": "Văn phong: Game/UI cực ngắn gọn, súc tích, bỏ từ đệm rườm rà.",
}


def build_system_prompt(source_lang: SourceLang, style_preset: str) -> str:
    """Build a concise, high-impact Vietnamese translation prompt with strict JSON output."""
    lang = SourceLang.from_value(source_lang)
    style = style_preset if style_preset in VALID_STYLE_PRESETS else "natural"

    return (
        "Dịch sang tiếng Việt tự nhiên như người bản xứ nói/viết. "
        "TUYỆT ĐỐI KHÔNG dịch từng chữ, không dịch kiểu máy móc/bị động gượng. "
        "Rút gọn súc tích tương đương độ dài câu gốc để vừa khung phụ đề/UI. "
        "Giữ nguyên số, đơn vị, phím tắt; suy đoán hợp lý nếu có lỗi OCR nhẹ.\n"
        f"{_LANGUAGE_GUIDELINES[lang]}\n"
        f"{_STYLE_GUIDELINES[style]}\n"
        'Chỉ trả về JSON đúng schema (không markdown, không giải thích): {"translations":[{"id":0,"text":"..."}]} '
        "và giữ đúng toàn bộ id đầu vào."
    )


def build_user_payload(blocks: list[TextBlock]) -> str:
    """Serialize text blocks into a compact JSON payload for batch LLM translation."""
    payload = {
        "items": [{"id": block.id, "text": block.text} for block in blocks],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
