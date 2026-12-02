from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

DELIVERIES = {"neutral": "Нейтрально", "question": "Вопрос", "happy": "Радостно", "sad": "Грустно",
              "angry": "Сердито", "whisper": "Тихо / шёпот", "shout": "Громко", "slow": "Медленно", "fast": "Быстро"}

@dataclass
class Cue:
    start: float
    end: float
    text: str
    speaker: str = "Диктор"
    confidence: float = 1.0
    source_text: str = ""
    delivery: str = "neutral"
    delivery_note: str = ""
    llm_note: str = ""

    def validate(self):
        if not math.isfinite(self.start) or not math.isfinite(self.end) or self.start < 0 or self.end <= self.start:
            raise ValueError("Начало должно быть ≥ 0, конец — больше начала.")
        if not self.text.strip() or not self.speaker.strip():
            raise ValueError("Укажите текст и персонажа.")
        if self.delivery not in DELIVERIES:
            raise ValueError("Неизвестная подача голоса.")


@dataclass
class Project:
    video: str = ""
    duration: float = 0.0
    audio_track: int = 0
    crop: list[float] = field(default_factory=lambda: [0.05, 0.70, 0.95, 0.97])
    voices: dict[str, str] = field(default_factory=lambda: {"Диктор": "ru_RU-denis-medium"})
    references: dict[str, str] = field(default_factory=dict)
    engine: str = "piper"
    follow_reference: bool = False
    max_speed: float = 1.6
    natural_timing: bool = True
    timing_extra: float = 2.0
    ocr_start: float = 0.0
    ocr_end: float | None = None
    ocr_pattern: str = "all"
    ocr_text_pattern: str = ""
    ocr_color: list[int] = field(default_factory=lambda: [255, 255, 255])
    ocr_tolerance: float = 70.0
    ocr_interval: float = 0.20
    ocr_mode: str = "subtitle"
    dialogue_only: bool = True
    aliases: dict[str, list[str]] = field(default_factory=dict)
    genders: dict[str, str] = field(default_factory=dict)
    voice_pools: dict[str, list[str]] = field(default_factory=lambda: {
        "male": ["ru_RU-denis-medium", "ru_RU-dmitri-medium", "ru_RU-ruslan-medium"],
        "female": ["ru_RU-irina-medium"]})
    f5_source: str = "F:/Programs/OvervoiceGTA6"
    f5_voices: dict[str, str] = field(default_factory=dict)
    f5_pools: dict[str, list[str]] = field(default_factory=lambda: {"male": [], "female": []})
    proxy_video: str = ""
    proxy_source: list = field(default_factory=list)
    ocr_cache: bool = True
    voice_samples: dict[str, list[dict]] = field(default_factory=dict)
    voice_variant_selection: dict[str,str] = field(default_factory=dict)
    allow_cross_language_reference: bool = False
    voice_cleanup: bool = True
    voice_source_language: str = 'en'
    verify_speech: bool = True
    sample_selection: dict[str, str] = field(default_factory=dict)
    export_selection: bool = False
    llm_endpoint: str = "http://127.0.0.1:1234/v1"
    llm_model: str = ""
    duplicate_gap: float = .12
    llm_after_ocr: bool = True
    llm_final_mode: bool = True
    llm_translate_foreign: bool = True
    llm_use_frames: bool = True
    llm_final_log: dict = field(default_factory=dict)
    cues: list[Cue] = field(default_factory=list)

    def validate(self):
        if not math.isfinite(self.timing_extra) or not 0<=self.timing_extra<=10:
            raise ValueError('Запас времени для речи должен быть от 0 до 10 секунд.')
        if not math.isfinite(self.duplicate_gap) or self.duplicate_gap < 0:
            raise ValueError('Допустимый разрыв дублей должен быть ≥ 0 секунд.')
        if not math.isfinite(self.duration) or self.duration < 0:
            raise ValueError("Некорректная длительность проекта.")
        if not isinstance(self.audio_track, int) or self.audio_track < 0:
            raise ValueError("Некорректная аудиодорожка.")
        if len(self.crop) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in self.crop):
            raise ValueError("Область OCR должна находиться внутри кадра.")
        if self.crop[0] >= self.crop[2] or self.crop[1] >= self.crop[3]:
            raise ValueError("Выделите прямоугольную область субтитров.")
        if not math.isfinite(self.ocr_start) or self.ocr_start < 0:
            raise ValueError("Некорректное начало диапазона OCR.")
        if self.ocr_end is not None and (not math.isfinite(self.ocr_end) or self.ocr_end <= self.ocr_start):
            raise ValueError("Конец диапазона OCR должен быть больше начала.")
        if self.ocr_pattern not in ("all", "white", "yellow", "color"):
            raise ValueError("Неизвестный паттерн OCR.")
        if len(self.ocr_color) != 3 or not all(isinstance(x, int) and 0 <= x <= 255 for x in self.ocr_color):
            raise ValueError("Некорректный цвет паттерна.")
        if not math.isfinite(self.ocr_tolerance) or not 1 <= self.ocr_tolerance <= 255:
            raise ValueError("Допуск цвета должен быть от 1 до 255.")
        if self.ocr_text_pattern:
            re.compile(self.ocr_text_pattern)
        if not math.isfinite(self.ocr_interval) or not 0.05 <= self.ocr_interval <= 2:
            raise ValueError("Шаг OCR должен быть от 0.05 до 2 секунд.")
        if self.ocr_mode not in ('subtitle','legacy'):
            raise ValueError('Неизвестный режим OCR.')
        for cue in self.cues:
            cue.validate()

    def save(self, path: Path):
        self.validate()
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps({"version": 1, **asdict(self)}, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if data.pop("version", None) != 1:
            raise ValueError("Неподдерживаемая версия проекта.")
        data["cues"] = [Cue(**cue) for cue in data["cues"]]
        project = cls(**data)
        project.validate()
        return project


def timestamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def parse_time(value: str) -> float:
    value = value.strip()
    if re.fullmatch(r"\d+(?:[.,]\d+)?", value):
        return float(value.replace(",", "."))
    match = re.fullmatch(r"(\d{1,}):([0-5]\d):([0-5]\d)[,.](\d{3})", value)
    if not match:
        raise ValueError("Время: ЧЧ:ММ:СС,мс или секунды, например 12.5.")
    h, m, s, ms = map(int, match.groups())
    return h * 3600 + m * 60 + s + ms / 1000


def read_srt(path: Path) -> list[Cue]:
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1251")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    result = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        if lines and lines[0].strip().isdigit():
            lines.pop(0)
        if not lines or "-->" not in lines[0]:
            raise ValueError(f"Неверный блок SRT № {len(result) + 1}.")
        start, end = lines.pop(0).split("-->", 1)
        cue = Cue(parse_time(start), parse_time(end.strip().split()[0]), "\n".join(lines).strip())
        cue.validate()
        result.append(cue)
    return sorted(result, key=lambda x: x.start)


def write_srt(cues: list[Cue], path: Path):
    blocks = []
    for i, cue in enumerate(sorted(cues, key=lambda x: x.start), 1):
        cue.validate()
        # Millisecond rounding must not produce a zero-length subtitle.
        end = max(round(cue.end * 1000), round(cue.start * 1000) + 1) / 1000
        text = f"{cue.speaker}: {cue.text.strip()}" if cue.source_text else cue.text.strip()
        blocks.append(f"{i}\n{timestamp(cue.start)} --> {timestamp(end)}\n{text}\n")
    Path(path).write_text("\n".join(blocks), encoding="utf-8-sig")
