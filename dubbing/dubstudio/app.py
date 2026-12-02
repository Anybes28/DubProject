from __future__ import annotations

import copy
from dataclasses import replace
import json
from datetime import datetime
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import uuid
import winsound

import cv2
from PIL import Image, ImageTk

from .media import Cancelled, audio_tracks, extract_reference, run_ffmpeg, create_proxy
from .dialogue import apply_cast, assign_from_pool, cast_dialogue, clean_text, collapse_duplicates
from .models import ROOT, VOICES, install_models
from .ocr import filter_image, recognize, OcrEnginePool
from .project import Cue, Project, DELIVERIES, parse_time, read_srt, timestamp, write_srt
from .speech import EnginePool, synthesize_cached, export_project, fit_clip, fit_with_reference, speech_window, SAMPLE_RATE
from .preview import PreviewDecoder, probe_video
from .timeline import RangeTimeline
from .cache import CACHE_DIR, digest, revision
from .samples import load_library, sync_shared_library
from .sample_ui import SampleLibrary
from .llm_ui import LlmDialog
from .llm import fingerprint
from .storage import prune_cache, settings as cache_settings
from .storage_ui import CacheDialog
import numpy as np
import wave

BG, PANEL, TEXT, MUTED, ACCENT = "#10151f", "#192230", "#edf1f7", "#9baec3", "#85e2bd"
PATTERNS = {"Без фильтра": "all", "Белые субтитры": "white", "Жёлтые субтитры": "yellow", "Цвет с образца": "color"}
PROFILE_FIELDS = ("crop", "ocr_pattern", "ocr_text_pattern", "ocr_color", "ocr_tolerance", "ocr_interval", "ocr_mode", "dialogue_only")
OCR_MODES = {'Субтитры · быстро':'subtitle','Старое масштабирование · сравнение':'legacy'}


class Studio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Дубль · локальная студия озвучки")
        self.geometry("1420x930")
        self.minsize(1180, 800)
        self.configure(bg=BG)
        self.project = apply_cast(Project())
        assign_from_pool(self.project, "Диктор", "male")
        if (Path(self.project.f5_source) / "models" / "f5-russian" / "f5-russian-v2-f16.tmod").is_file():
            self.project.engine = "f5"
        load_library(self.project)
        for name in self.project.voice_samples:
            if name not in self.project.voices:
                assign_from_pool(self.project, name, "unknown")
        self.engine_pool = EnginePool()
        self.ocr_pool = OcrEnginePool()
        self.decoder = None
        self.preview_epoch = 0
        self.frame_request_timer = None
        self.displayed_position = None
        self.displayed_source = None
        self.range_start, self.range_end = tk.DoubleVar(value=0), tk.DoubleVar(value=1)
        self.range_start_text, self.range_end_text = tk.StringVar(), tk.StringVar()
        self.project_path = None
        self.library_poll_time = 0
        self.library_stamp = None
        self.dirty = False
        self.busy = False
        self.playing = False
        self.picking_color = False
        self.capture = None
        self.current_index = None
        self.llm_undo = None
        self.refreshing = False
        self.queue = queue.Queue()
        self.cancel = threading.Event()
        self.scratch = tempfile.TemporaryDirectory(prefix="dub-preview-")
        self.preview = Path(self.scratch.name) / "preview.wav"
        self.buttons = []
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.build_style()
        self.build_ui()
        self.poll_timer = self.after(30, self.poll)

    def build_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL, font=("Segoe UI", 10))
        style.configure("TButton", padding=(10, 7), background=PANEL, foreground=TEXT)
        style.map("TButton", background=[("active", "#2e4454")], foreground=[("disabled", "#657488")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#0e3024", font=("Segoe UI", 10, "bold"))
        style.configure("TEntry", fieldbackground=PANEL, insertcolor=TEXT, padding=5)
        style.configure("TCombobox", fieldbackground=PANEL, arrowcolor=TEXT, padding=4)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=36, borderwidth=0)
        style.configure("Treeview.Heading", background="#263547", foreground=MUTED, padding=8)
        style.map("Treeview", background=[("selected", "#2a5b52")])
        style.configure("TNotebook.Tab", padding=(14, 9))
        style.configure("Horizontal.TProgressbar", background=ACCENT)

    def button(self, parent, text, command, accent=False):
        button = ttk.Button(parent, text=text, command=lambda: self.safe(command), style="Accent.TButton" if accent else "TButton")
        self.buttons.append(button)
        return button

    def safe(self, command):
        if self.busy:
            return
        try:
            command()
        except Exception as error:
            messagebox.showerror("Дубль", str(error), parent=self)

    def label(self, parent, text, **kwargs):
        widget = ttk.Label(parent, text=text, **kwargs)
        widget.pack(anchor="w", pady=(10, 5))
        return widget

    def scroll_panel(self, parent):
        canvas = tk.Canvas(parent, bg=BG, highlightthickness=0, width=500)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        content = ttk.Frame(canvas, padding=14)
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        def wheel(event):
            target = self.winfo_containing(event.x_root, event.y_root)
            while target is not None:
                if target == content:
                    canvas.yview_scroll(-int(event.delta / 120), "units")
                    break
                target = getattr(target, "master", None)
        self.bind_all("<MouseWheel>", wheel, add="+")
        return content

    def build_ui(self):
        head = ttk.Frame(self, padding=(22, 14))
        head.pack(fill="x")
        ttk.Label(head, text="ДУБЛЬ", font=("Segoe UI", 23, "bold"), foreground=ACCENT).pack(side="left")
        ttk.Label(head, text="  Русские субтитры → голоса → дорожка для монтажа", foreground=MUTED).pack(side="left", padx=12)
        self.button(head, "Открыть проект", self.open_project).pack(side="right", padx=4)
        self.button(head, "Сохранить", self.save_project).pack(side="right", padx=4)
        self.button(head, "Установить модели", self.models).pack(side="right", padx=4)
        self.button(head, "Кэш и место…", self.open_cache).pack(side="right", padx=4)

        split = ttk.Panedwindow(self, orient="horizontal")
        split.pack(fill="both", expand=True, padx=20)
        left, right = ttk.Frame(split, width=530), ttk.Frame(split)
        split.add(left, weight=4)
        split.add(right, weight=6)
        notebook = self.notebook = ttk.Notebook(left)
        notebook.pack(fill="both", expand=True, padx=(0, 14))
        video_host, voices_host = ttk.Frame(notebook), ttk.Frame(notebook)
        notebook.add(video_host, text="01 / Видео и OCR")
        notebook.add(voices_host, text="02 / Голоса и экспорт")
        video, voices = self.scroll_panel(video_host), self.scroll_panel(voices_host)
        self.video_panel = video

        self.button(video, "Выбрать видео…", self.open_video, True).pack(fill="x")
        self.video_label = ttk.Label(video, text="Видео не выбрано", foreground=MUTED, wraplength=480)
        self.video_label.pack(fill="x", pady=8)
        self.canvas = tk.Canvas(video, width=500, height=280, bg="#080c12", highlightthickness=0)
        self.canvas.pack(fill="x")
        self.canvas.create_text(250, 140, text="Выберите видео\nОбведите субтитры мышью", fill=MUTED, justify="center", font=("Segoe UI", 13))
        self.canvas.bind("<ButtonPress-1>", self.crop_begin)
        self.canvas.bind("<B1-Motion>", self.crop_drag)
        self.canvas.bind("<ButtonRelease-1>", self.crop_end)
        self.canvas.bind("<Configure>", lambda event: self.show_frame())
        self.position = tk.DoubleVar(value=0)
        self.timeline = RangeTimeline(video, self.position, self.range_start, self.range_end, self.seek, self.change_range)
        self.timeline.pack(fill="x", pady=5)
        self.position_label = ttk.Label(video, text="00:00:00,000", foreground=MUTED)
        self.position_label.pack(anchor="w")
        self.label(video, "Аудиодорожка с речью / референс")
        self.track = ttk.Combobox(video, state="readonly", values=[], width=48)
        self.track.pack(fill="x")
        self.track.bind("<<ComboboxSelected>>", self.set_track)
        controls = ttk.Frame(video)
        controls.pack(fill="x", pady=8)
        self.button(controls, "▶ Превью 15 с", self.play_video).pack(side="left", padx=(0, 6))
        self.button(controls, "Слушать исходник", self.listen_reference).pack(side="left")
        self.button(controls, "Стоп", self.stop_video).pack(side="left", padx=6)
        self.loop_preview = tk.BooleanVar(value=False)
        ttk.Checkbutton(video, text="Повторять выбранный диапазон", variable=self.loop_preview).pack(anchor="w", pady=3)
        row = ttk.Frame(video)
        row.pack(fill="x", pady=4)
        self.button(row, "Приблизить диапазон", self.timeline.zoom_range).pack(side="left")
        self.button(row, "Вся шкала", self.timeline.full_view).pack(side="right")
        row = ttk.Frame(video)
        row.pack(fill="x", pady=5)
        for label, variable in [("От", self.range_start_text), ("До", self.range_end_text)]:
            ttk.Label(row, text=label).pack(side="left", padx=(0,4))
            ttk.Entry(row, textvariable=variable, width=14).pack(side="left", padx=(0,7))
        self.button(row, "Задать", self.apply_exact_range).pack(side="right")
        row = ttk.Frame(video)
        row.pack(fill="x", pady=5)
        self.button(row, "Кадр → От", lambda: self.range_from_frame("От")).pack(side="left")
        self.button(row, "Кадр → До", lambda: self.range_from_frame("До")).pack(side="left", padx=5)
        self.button(row, "Всё видео", self.full_range).pack(side="right")
        self.label(video, "Область OCR выделяется рамкой на кадре.", foreground=MUTED)
        row = ttk.Frame(video)
        row.pack(fill="x", pady=6)
        self.button(row, "Создать лёгкое превью 540p", self.build_proxy).pack(side="left")
        self.use_proxy = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="Использовать", variable=self.use_proxy, command=self.reset_preview).pack(side="right")
        self.label(video, "Паттерн внешнего вида")
        self.pattern = ttk.Combobox(video, state="readonly", values=list(PATTERNS))
        self.pattern.current(0)
        self.pattern.pack(fill="x")
        self.pattern.bind("<<ComboboxSelected>>", lambda event: self.pattern_changed())
        row = ttk.Frame(video)
        row.pack(fill="x", pady=6)
        self.button(row, "Взять цвет с кадра", self.pick_color).pack(side="left")
        self.mask_preview = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="Показать маску", variable=self.mask_preview, command=self.show_frame).pack(side="right")
        row = ttk.Frame(video)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="Допуск цвета").pack(side="left")
        self.color_tolerance = tk.DoubleVar(value=70)
        ttk.Scale(row, from_=5, to=200, variable=self.color_tolerance, command=lambda value: self.pattern_changed()).pack(side="left", fill="x", expand=True, padx=10)
        self.label(video, "Текстовый паттерн (необязательно, регулярное выражение)")
        self.dialogue_only = tk.BooleanVar(value=True)
        ttk.Checkbutton(video, text="Только «Имя: реплика» · убрать кавычки и ремарки", variable=self.dialogue_only).pack(anchor="w", pady=5)
        self.text_pattern = tk.StringVar(value="")
        ttk.Entry(video, textvariable=self.text_pattern).pack(fill="x")
        ttk.Label(video, text="Например: [А-Яа-яЁё] — оставить русский текст.\nГруппа (?P<text>...) — извлечь только текст реплики.", foreground=MUTED).pack(anchor="w", pady=4)
        self.label(video, "Профиль области и паттерна")
        self.profile_list = ttk.Combobox(video, state="readonly", values=self.profile_names())
        self.profile_list.pack(fill="x")
        row = ttk.Frame(video)
        row.pack(fill="x", pady=5)
        self.button(row, "Сохранить профиль…", self.save_profile).pack(side="left")
        self.button(row, "Применить профиль", self.apply_profile).pack(side="right")
        row = ttk.Frame(video)
        row.pack(fill="x", pady=8)
        ttk.Label(row, text="Шаг OCR, с").pack(side="left")
        self.interval = tk.StringVar(value="0.20")
        ttk.Entry(row, textvariable=self.interval, width=7).pack(side="left", padx=10)
        self.button(row, "Распознать субтитры", self.start_ocr, True).pack(side="right")
        self.use_ocr_cache = tk.BooleanVar(value=True)
        ttk.Checkbutton(video, text="Кэш OCR и пропуск одинаковых кадров", variable=self.use_ocr_cache).pack(anchor="w", pady=4)
        self.ocr_mode = tk.StringVar(value='Субтитры · быстро')
        ttk.Combobox(video,state='readonly',textvariable=self.ocr_mode,values=list(OCR_MODES)).pack(fill='x',pady=4)
        ttk.Label(video, text="При шаге 0.20 с погрешность границ обычно до 0.10 с.\nOCR требует проверки текста и границ реплик.\nИсходное видео должно содержать русские субтитры.", foreground=MUTED, wraplength=480).pack(anchor="w", pady=10)

        self.label(voices, "Локальный движок")
        self.engine = ttk.Combobox(voices, state="readonly", values=["Piper · стандартные голоса", "XTTS · голос и стиль по референсу", "F5 · AMD/Vulkan · голоса Overvoice", "CosyVoice 3 · образцы и исходная речь"])
        self.engine.current({"piper": 0, "xtts": 1, "f5": 2, "cosyvoice": 3}[self.project.engine])
        self.engine.pack(fill="x")
        self.engine.bind("<<ComboboxSelected>>", self.settings_changed)
        self.label(voices, "Персонаж")
        self.speaker_list = ttk.Combobox(voices, state="readonly")
        self.speaker_list.pack(fill="x")
        self.speaker_list.bind("<<ComboboxSelected>>", lambda event: self.show_voice())
        self.cast_label = ttk.Label(voices, text="100 персонажей и полные имена импортированы из Overvoice", foreground=MUTED, wraplength=480)
        self.cast_label.pack(anchor="w", pady=5)
        self.button(voices, "+ Добавить персонажа", self.add_speaker).pack(fill="x", pady=6)
        row = ttk.Frame(voices)
        row.pack(fill="x", pady=5)
        ttk.Label(row, text="Пол").pack(side="left")
        self.gender = ttk.Combobox(row, state="readonly", values=["Не определён", "Мужской", "Женский"], width=17)
        self.gender.pack(side="left", padx=10)
        self.gender.bind("<<ComboboxSelected>>", self.character_changed)
        self.button(row, "Назначить из пула", self.assign_pool).pack(side="right")
        self.label(voices, "Полные имена и варианты (через ;)")
        self.aliases_text = tk.StringVar()
        ttk.Entry(voices, textvariable=self.aliases_text).pack(fill="x")
        self.button(voices, "Сохранить варианты имени", self.character_changed).pack(fill="x", pady=5)
        self.label(voices, "Голос Piper")
        self.voice_list = ttk.Combobox(voices, state="readonly", values=list(VOICES.values()))
        self.voice_list.pack(fill="x")
        self.voice_list.bind("<<ComboboxSelected>>", self.assign_voice)
        self.label(voices, "Профиль Overvoice · F5 / CosyVoice")
        self.f5_list = ttk.Combobox(voices, state="readonly", values=self.available_f5())
        self.f5_list.pack(fill="x")
        self.f5_list.bind("<<ComboboxSelected>>", self.assign_f5)
        self.button(voices, "Мужской и женский пулы голосов…", self.configure_pools).pack(fill="x", pady=6)
        self.button(voices, "Папка существующего Overvoice / F5…", self.choose_f5_source).pack(fill="x", pady=4)
        self.button(voices, "Библиотека образцов / дообучение…", self.open_samples, True).pack(fill="x", pady=7)
        self.button(voices, "Лаборатория голосов · сбор и тесты…", self.open_voice_lab).pack(fill='x',pady=4)
        self.button(voices, "Автосборка русских голосов · заменить текущие…", self.auto_build_voices).pack(fill='x',pady=4)
        self.button(voices, "Освободить память моделей", self.release_engines).pack(fill="x", pady=4)
        self.label(voices, "WAV-референс персонажа для XTTS / CosyVoice")
        self.ref_label = ttk.Label(voices, text="Не назначен", foreground=MUTED, wraplength=480)
        self.ref_label.pack(fill="x", pady=4)
        self.button(voices, "Выбрать WAV-референс…", self.assign_reference).pack(fill="x", pady=4)
        self.button(voices, "Добавить реплику в библиотеку…", self.samples_from_cue).pack(fill="x", pady=4)
        ttk.Label(voices, text="Для голоса: 6–15 с чистой речи одного персонажа.\nXTTS / CosyVoice используют образцы; Piper — стандартные голоса. Установка: setup_xtts.bat / setup_cosyvoice.bat.", foreground=MUTED, wraplength=480).pack(anchor="w", pady=8)
        self.follow = tk.BooleanVar(value=False)
        ttk.Checkbutton(voices, text="Учитывать выбранную исходную дорожку", variable=self.follow, command=self.settings_changed).pack(anchor="w", pady=8)
        ttk.Label(voices, text="Piper / F5: внешние паузы и громкость.\nXTTS / CosyVoice: аудио реплики также передаётся как стилевой референс. Точный перенос эмоций экспериментальный.\nCosyVoice берёт голос из библиотеки, WAV или назначенного профиля Overvoice. Музыка и эффекты могут мешать.", foreground=MUTED, wraplength=480).pack(anchor="w")
        row = ttk.Frame(voices)
        row.pack(fill="x", pady=14)
        ttk.Label(row, text="Максимальное ускорение ×").pack(side="left")
        self.max_speed = tk.StringVar(value="1.6")
        ttk.Entry(row, textvariable=self.max_speed, width=6).pack(side="left", padx=8)
        self.natural_timing = tk.BooleanVar(value=self.project.natural_timing)
        self.verify_speech = tk.BooleanVar(value=self.project.verify_speech)
        ttk.Checkbutton(voices,text='Проверять полноту речи локальным ASR · повторять пропущенные слова',variable=self.verify_speech).pack(anchor='w',pady=4)
        self.allow_cross_language = tk.BooleanVar(value=self.project.allow_cross_language_reference)
        ttk.Checkbutton(voices,text='Разрешить иностранные / непроверенные WAV-референсы (риск акцента)',variable=self.allow_cross_language).pack(anchor='w',pady=4)
        ttk.Checkbutton(voices,text='Мягкая подгонка · естественный темп, возможны наложения',variable=self.natural_timing).pack(anchor='w',pady=6)
        row = ttk.Frame(voices)
        row.pack(fill='x')
        ttk.Label(row,text='Использовать паузу после реплики, до секунд:').pack(side='left')
        self.timing_extra = tk.StringVar(value=str(self.project.timing_extra))
        ttk.Entry(row,textvariable=self.timing_extra,width=6).pack(side='left',padx=8)
        self.stems = tk.BooleanVar(value=True)
        ttk.Checkbutton(voices, text="Отдельный WAV на каждого персонажа", variable=self.stems).pack(anchor="w", pady=6)
        self.export_selection = tk.BooleanVar(value=self.project.export_selection)
        ttk.Checkbutton(voices, text="Тест: компактный WAV только выбранного диапазона", variable=self.export_selection).pack(anchor="w", pady=6)
        self.button(voices, "Экспортировать озвучку…", self.export, True).pack(fill="x", pady=12)
        ttk.Label(voices, text="WAV 48 кГц · 24 бит · стерео\nНачало дорожки = начало видео. Паузы сохраняются.\nТакже: русский SRT, проект и отчет таймингов CSV.", foreground=MUTED, wraplength=480).pack(anchor="w")

        toolbar = ttk.Frame(right)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Label(toolbar, text="РЕПЛИКИ", font=("Segoe UI", 13, "bold")).pack(side="left")
        self.button(toolbar, "Импорт SRT", self.import_srt).pack(side="right", padx=3)
        self.button(toolbar, "Экспорт SRT", self.export_srt).pack(side="right", padx=3)
        self.button(toolbar, "Откат правок", self.undo_llm).pack(side="right", padx=3)
        self.button(toolbar, "LLM-проверка…", self.open_llm).pack(side="right", padx=3)
        frame = ttk.Frame(right)
        frame.pack(fill="both", expand=True)
        columns = ("n", "start", "end", "speaker", "text")
        self.table = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse")
        for key, title, width in zip(columns, ["№", "Начало", "Конец", "Персонаж", "Текст"], [40, 100, 100, 105, 300]):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=35, stretch=key in ("text", "speaker"))
        self.table.tag_configure("review", foreground="#f4c578")
        self.table.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind("<<TreeviewSelect>>", self.select_cue)
        self.count_label = ttk.Label(right, text="0 реплик · желтым: OCR с низкой уверенностью", foreground=MUTED)
        self.count_label.pack(anchor="w", pady=7)
        edit = ttk.Frame(right, padding=(0, 5))
        # Reserve the editor before the expanding table claims vertical space.
        edit.pack(fill="x", side="bottom", before=frame)
        self.count_label.pack_configure(side="bottom", before=frame)
        times = ttk.Frame(edit)
        times.pack(fill="x")
        self.start_time, self.end_time = tk.StringVar(), tk.StringVar()
        for label, variable in [("Начало", self.start_time), ("Конец", self.end_time)]:
            ttk.Label(times, text=label).pack(side="left", padx=(0, 5))
            ttk.Entry(times, textvariable=variable, width=14).pack(side="left", padx=(0, 10))
        self.cue_speaker = ttk.Combobox(times, state="readonly", width=15)
        self.cue_speaker.pack(side="right")
        self.text = tk.Text(edit, height=5, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                            relief="flat", font=("Segoe UI", 12), wrap="word", padx=10, pady=10)
        self.text.pack(fill="x", pady=10)
        delivery_row = ttk.Frame(edit)
        delivery_row.pack(fill="x")
        ttk.Label(delivery_row,text="Подача CosyVoice").pack(side="left",padx=(0,8))
        self.delivery = tk.StringVar(value=DELIVERIES['neutral'])
        ttk.Combobox(delivery_row,state='readonly',textvariable=self.delivery,values=list(DELIVERIES.values()),width=18).pack(side='left')
        self.delivery_note_label = ttk.Label(edit,text='',wraplength=680,foreground=MUTED)
        self.delivery_note_label.pack(fill='x',pady=(4,0))
        self.raw_label = ttk.Label(edit, text="", foreground=MUTED, wraplength=680)
        self.raw_label.pack(fill="x", pady=(0, 7))
        row = ttk.Frame(edit)
        row.pack(fill="x")
        self.button(row, "Применить", self.apply_cue, True).pack(side="left")
        self.button(row, "Слушать озвучку", self.preview_cue).pack(side="left", padx=5)
        self.button(row, "Пересоздать", lambda: self.preview_cue(force=True)).pack(side="left", padx=5)
        self.button(row, "+ Реплика", self.add_cue).pack(side="right")
        self.button(row, "Удалить", self.delete_cue).pack(side="right", padx=5)

        row = ttk.Frame(edit)
        row.pack(fill="x", pady=(6, 0))
        for title, method in [("К моменту в видео", self.jump_to_cue), ("Исходный звук", self.listen_reference),
                              ("Реплика → диапазон", self.cue_to_range), ("Образцы персонажа", self.samples_from_cue)]:
            self.button(row, title, method).pack(side="left", padx=(0, 5))

        row = ttk.Frame(edit)
        row.pack(fill="x", pady=(6, 0))
        self.button(row, "Схлопнуть дубли", self.configure_collapse).pack(side="left")
        ttk.Label(row, text="Выбор диапазона и допустимого разрыва", foreground=MUTED).pack(side="left", padx=8)

        footer = ttk.Frame(self, padding=(20, 12))
        footer.pack(fill="x", side="bottom", before=split)
        self.status = tk.StringVar(value="Готово · Все вычисления локальные. Интернет нужен только для установки моделей.")
        ttk.Label(footer, textvariable=self.status, wraplength=1100).pack(anchor="w")
        self.progress = ttk.Progressbar(footer, maximum=1)
        self.progress.pack(fill="x", side="left", expand=True, pady=(8, 0))
        self.cancel_button = ttk.Button(footer, text="Отмена", command=self.cancel.set, state="disabled")
        self.cancel_button.pack(side="right", padx=(10, 0))
        self.refresh_speakers()

    def task(self, operation, done, *, maintain=True):
        if self.busy:
            return
        self.stop_video()
        self.busy = True
        self.timeline.enabled = False
        self.cancel.clear()
        self.status.set("Выполняется фоновая операция…")
        self.progress["value"] = 0
        for button in self.buttons:
            button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.locked_controls = []
        def lock(parent):
            for child in parent.winfo_children():
                if isinstance(child, (ttk.Entry, ttk.Combobox, ttk.Scale, ttk.Checkbutton)):
                    if "disabled" not in child.state():
                        child.state(["disabled"])
                        self.locked_controls.append(child)
                lock(child)
        lock(self)
        self.text.configure(state="disabled")
        protected = [self.project.proxy_video] if self.project.proxy_video else []

        def worker():
            try:
                if maintain:
                    prune_cache(protected=protected)
                result = operation(self.cancel, lambda value, message: setattr(self, "progress_notice", (value, message)))
                if maintain:
                    prune_cache(protected=protected+([str(result)] if isinstance(result,Path) else []))
                self.queue.put(("done", (done, result)))
            except Exception as error:
                if isinstance(error, Cancelled):
                    self.engine_pool.close()
                self.queue.put(("error", (error, traceback.format_exc())))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        if not self.busy and time.monotonic()-self.library_poll_time>=2:
            self.library_poll_time=time.monotonic()
            try:
                paths=[ROOT/'data/voice-library.json',ROOT/'data/voice-profiles.json']
                stamp=tuple(p.stat().st_mtime_ns if p.exists() else None for p in paths)
                if stamp!=self.library_stamp:
                    changed=sync_shared_library(self.project,exclude=getattr(self,'unsaved_voice_banks',()))
                    self.library_stamp=stamp
                    if changed:
                        for name in changed:
                            if name not in self.project.voices:
                                self.project.genders[name]='unknown'
                                assign_from_pool(self.project,name,'unknown')
                        self.dirty=True
                        self.refresh_speakers()
                        self.status.set('Обновлены сохранённые голоса: '+', '.join(changed[:5])+('…' if len(changed)>5 else ''))
            except (OSError,ValueError,TypeError):
                pass  # An atomic save in the other tool may still be in progress.
        notice = getattr(self, "progress_notice", None)
        if notice is not None:
            self.progress_notice = None
            self.progress["value"], message = notice
            self.status.set(message)
        self.poll_preview()
        try:
            while True:
                kind, data = self.queue.get_nowait()
                if kind == "progress":
                    self.progress["value"], message = data
                    self.status.set(message)
                else:
                    self.busy = False
                    self.timeline.enabled = True
                    for button in self.buttons:
                        button.configure(state="normal")
                    self.cancel_button.configure(state="disabled")
                    for control in self.locked_controls:
                        if control.winfo_exists():
                            control.state(["!disabled"])
                    self.text.configure(state="normal")
                    if kind == "done":
                        callback, result = data
                        self.safe(lambda: callback(result))
                    else:
                        error, detail = data
                        self.status.set(str(error))
                        if not isinstance(error, Cancelled):
                            (ROOT / "workspace").mkdir(exist_ok=True)
                            (ROOT / "workspace/last-error.log").write_text(detail, encoding="utf-8")
                            messagebox.showerror("Операция не завершена", str(error), parent=self)
        except queue.Empty:
            pass
        self.poll_timer = self.after(30, self.poll)

    def settings_changed(self, event=None):
        if not self.busy:
            self.project.engine = ["piper", "xtts", "f5", "cosyvoice"][self.engine.current()]
            self.project.follow_reference = self.follow.get()
            self.dirty = True

    def sync_settings(self):
        self.settings_changed()
        self.project.max_speed = float(self.max_speed.get().replace(",", "."))
        self.project.natural_timing = self.natural_timing.get()
        self.project.verify_speech = self.verify_speech.get()
        self.project.allow_cross_language_reference = self.allow_cross_language.get()
        self.project.timing_extra = float(self.timing_extra.get().replace(',','.'))
        self.project.export_selection = self.export_selection.get()
        self.sync_ocr()

    def sync_ocr(self):
        self.project.ocr_start = self.range_start.get()
        self.project.ocr_end = self.range_end.get() if self.project.video else None
        self.project.ocr_pattern = PATTERNS[self.pattern.get()]
        self.project.ocr_text_pattern = self.text_pattern.get().strip()
        self.project.ocr_tolerance = self.color_tolerance.get()
        self.project.ocr_interval = float(self.interval.get().replace(",", "."))
        self.project.dialogue_only = self.dialogue_only.get()
        self.project.ocr_cache = self.use_ocr_cache.get()
        self.project.ocr_mode = OCR_MODES[self.ocr_mode.get()]

    def profile_names(self):
        path = ROOT / "data" / "ocr-profiles.json"
        return list(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else []

    def save_profile(self):
        self.sync_ocr()
        self.project.validate()
        name = simpledialog.askstring("Профиль OCR", "Название игры / профиля:", initialvalue=self.profile_list.get(), parent=self)
        if not name or not name.strip():
            return
        name = name.strip()
        path = ROOT / "data" / "ocr-profiles.json"
        profiles = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if name in profiles and not messagebox.askyesno("Профиль", "Обновить существующий профиль?", parent=self):
            return
        profiles[name] = {key: copy.deepcopy(getattr(self.project, key)) for key in PROFILE_FIELDS}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
        self.profile_list["values"] = list(profiles)
        self.profile_list.set(name)
        self.dirty = True
        self.status.set(f"Профиль «{name}» сохранён: область, цвет, паттерн и шаг OCR.")

    def apply_profile(self):
        name = self.profile_list.get()
        if not name:
            raise ValueError("Выберите сохранённый профиль.")
        profiles = json.loads((ROOT / "data" / "ocr-profiles.json").read_text(encoding="utf-8"))
        candidate = copy.deepcopy(self.project)
        for key in PROFILE_FIELDS:
            if key in profiles[name]:
                setattr(candidate, key, profiles[name][key])
        candidate.validate()
        self.project = candidate
        self.load_ocr_ui()
        self.dirty = True
        self.status.set(f"Профиль «{name}» применён. Область масштабируется вместе с разрешением видео.")

    def load_ocr_ui(self):
        self.pattern.set(next(key for key, value in PATTERNS.items() if value == self.project.ocr_pattern))
        self.text_pattern.set(self.project.ocr_text_pattern)
        self.color_tolerance.set(self.project.ocr_tolerance)
        self.interval.set(str(self.project.ocr_interval))
        self.dialogue_only.set(self.project.dialogue_only)
        self.use_ocr_cache.set(self.project.ocr_cache)
        self.ocr_mode.set(next(label for label,key in OCR_MODES.items() if key == self.project.ocr_mode))
        self.range_start.set(self.project.ocr_start)
        self.range_end.set(self.project.duration if self.project.ocr_end is None else self.project.ocr_end)
        self.update_range_labels()
        self.show_frame()

    def pattern_changed(self):
        if self.busy:
            return
        self.project.ocr_pattern = PATTERNS[self.pattern.get()]
        self.project.ocr_tolerance = self.color_tolerance.get()
        self.dirty = True
        self.show_frame()

    def update_range_labels(self):
        self.range_start_text.set(timestamp(self.range_start.get()))
        self.range_end_text.set(timestamp(self.range_end.get()))
        self.timeline.redraw()

    def apply_exact_range(self):
        start, end = parse_time(self.range_start_text.get()), parse_time(self.range_end_text.get())
        if not 0 <= start < end <= self.project.duration:
            raise ValueError("Диапазон должен находиться внутри видео: От < До.")
        self.range_start.set(start)
        self.range_end.set(end)
        self.change_range("От")


    def change_range(self, edge):
        if self.busy:
            return
        duration = self.project.duration
        if duration <= 0:
            return
        if self.range_start.get() >= self.range_end.get():
            if edge == "От":
                self.range_start.set(max(0, self.range_end.get()-min(.1, duration)))
            else:
                self.range_end.set(min(duration, self.range_start.get()+min(.1, duration)))
        self.project.ocr_start, self.project.ocr_end = self.range_start.get(), self.range_end.get()
        self.update_range_labels()
        self.position.set(self.range_start.get() if edge == "От" else max(0, self.range_end.get()-.05))
        self.show_frame()
        self.dirty = True

    def range_from_frame(self, edge):
        (self.range_start if edge == "От" else self.range_end).set(self.position.get())
        self.change_range(edge)

    def full_range(self):
        self.range_start.set(0)
        self.range_end.set(self.project.duration)
        self.project.ocr_start, self.project.ocr_end = 0, self.project.duration if self.project.duration else None
        self.update_range_labels()
        self.dirty = True

    def pick_color(self):
        if self.capture is None:
            raise ValueError("Сначала выберите видео.")
        self.stop_video()
        self.picking_color = True
        self.status.set("Щёлкните по букве субтитров на кадре. Выбранный цвет сохранится в профиле.")

    def models(self):
        self.task(install_models, lambda result: self.status.set("OCR и четыре русских голоса установлены. Можно работать без интернета."))

    def open_video(self):
        path = filedialog.askopenfilename(title="Видео", filetypes=[("Видео", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v"), ("Все файлы", "*.*")])
        if not path:
            return
        def done(metadata):
            self.project.video, self.capture = path, path
            self.project.duration = metadata["duration"]
            self.project.audio_track = 0
            self.project.ocr_start, self.project.ocr_end = 0, self.project.duration
            self.project.proxy_video, self.project.proxy_source = "", []
            self.displayed_position, self.displayed_source = None, None
            self.dirty = True
            self.load_video_ui(metadata["tracks"])
        self.task(lambda cancel, progress: probe_video(path), done)

    def load_video_ui(self, tracks=None):
        self.capture = self.project.video or None
        self.video_label.configure(text=Path(self.project.video).name)
        self.timeline.configure_duration(self.project.duration)
        self.load_ocr_ui()
        self.position.set(0)
        if tracks is None:
            path = self.project.video
            self.task(lambda cancel, progress: probe_video(path), lambda metadata: self.load_video_ui(metadata["tracks"]))
            return
        self.track["values"] = tracks
        if tracks:
            self.track.current(min(self.project.audio_track, len(tracks)-1))
            self.project.audio_track = self.track.current()
        else:
            self.track.set("В видео нет аудиодорожек")
        self.show_frame()

    def preview_source(self):
        if self.use_proxy.get() and self.project.proxy_video and Path(self.project.proxy_video).is_file() and self.project.proxy_source == revision(self.project.video):
            return self.project.proxy_video
        return self.project.video

    def reset_preview(self):
        self.stop_video()
        self.displayed_source = None
        self.show_frame()

    def build_proxy(self):
        if not self.project.video:
            raise ValueError("Выберите видео.")
        video = self.project.video
        stamp = revision(video)
        output = CACHE_DIR/"proxies"/(digest(stamp)+".mp4")
        def operation(cancel, progress):
            cap = cache_settings()['limit_mb']*1048576
            if output.is_file() and output.stat().st_size > cap:
                raise ValueError('Существующий прокси превышает лимит кэша. Очистите прокси или увеличьте лимит в «Кэш и место».')
            return output if output.is_file() else create_proxy(video, output, cancel, progress,
                max_bytes=cap,expected_duration=self.project.duration)
        def done(path):
            self.project.proxy_video, self.project.proxy_source = str(path), stamp
            self.dirty = True
            self.use_proxy.set(True)
            self.reset_preview()
            self.status.set("Лёгкое превью подключено. OCR читает оригинальное видео.")
        self.task(operation, done)

    def set_track(self, event=None):
        if not self.busy:
            self.project.audio_track = max(0, self.track.current())
            self.dirty = True

    def seek(self, value=None):
        if self.playing:
            self.stop_video()
        self.position_label.configure(text=timestamp(self.position.get()))
        self.show_frame()

    def show_frame(self):
        if not self.capture:
            return
        source = self.preview_source()
        if self.displayed_source == source and self.displayed_position == self.position.get() and hasattr(self, "last_frame"):
            self.render_frame(self.last_frame)
            return
        if self.frame_request_timer is not None:
            self.after_cancel(self.frame_request_timer)
            self.frame_request_timer = None
        if not self.playing:
            self.preview_epoch += 1
            self.frame_request_timer = self.after(70, self.request_frame)
        else:
            self.request_frame()

    def request_frame(self):
        self.frame_request_timer = None
        if not self.capture:
            return
        if self.decoder is None:
            self.decoder = PreviewDecoder()
        self.decoder.request(self.preview_epoch, self.preview_source(), self.position.get(),
                             min(1280, max(320, self.canvas.winfo_width())), min(720, max(180, self.canvas.winfo_height())))

    def poll_preview(self):
        if self.decoder is None:
            return
        result = self.decoder.poll()
        if result is None:
            return
        epoch, position, frame, error = result
        if epoch != self.preview_epoch:
            return
        if error:
            self.status.set(error)
            return
        self.displayed_position, self.displayed_source = position, self.preview_source()
        self.render_frame(frame)

    def render_frame(self, frame):
        self.last_frame = frame.copy()
        frame = frame.copy()
        if self.mask_preview.get():
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = self.project.crop
            ix1, iy1, ix2, iy2 = round(x1*w), round(y1*h), round(x2*w), round(y2*h)
            if ix2 > ix1 and iy2 > iy1:
                frame[iy1:iy2, ix1:ix2] = filter_image(frame[iy1:iy2, ix1:ix2], PATTERNS[self.pattern.get()], self.project.ocr_color, self.color_tolerance.get())
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        image.thumbnail((width, height))
        self.image_bounds = ((width-image.width)/2, (height-image.height)/2, image.width, image.height)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(width/2, height/2, image=self.photo)
        self.draw_crop()

    def draw_crop(self):
        if not hasattr(self, "image_bounds"):
            return
        ox, oy, w, h = self.image_bounds
        x1, y1, x2, y2 = self.project.crop
        self.canvas.delete("crop")
        self.canvas.create_rectangle(ox+x1*w, oy+y1*h, ox+x2*w, oy+y2*h, outline=ACCENT, width=2, tags="crop")

    def point(self, event):
        ox, oy, w, h = self.image_bounds
        return max(0, min(1, (event.x-ox)/w)), max(0, min(1, (event.y-oy)/h))

    def crop_begin(self, event):
        if not self.busy and hasattr(self, "image_bounds"):
            if self.picking_color:
                x, y = self.point(event)
                h, w = self.last_frame.shape[:2]
                bgr = self.last_frame[min(h-1, round(y*h)), min(w-1, round(x*w))]
                self.project.ocr_color = list(map(int, bgr[::-1]))
                self.pattern.set("Цвет с образца")
                self.picking_color = False
                self.pattern_changed()
                self.status.set(f"Выбран цвет RGB {self.project.ocr_color}. Настройте допуск и проверьте маску.")
                return
            self.crop_origin = self.point(event)

    def crop_drag(self, event):
        if self.busy or not hasattr(self, "crop_origin"):
            return
        x, y = self.point(event)
        ox, oy = self.crop_origin
        self.project.crop = [min(x, ox), min(y, oy), max(x, ox), max(y, oy)]
        self.draw_crop()

    def crop_end(self, event):
        if hasattr(self, "crop_origin"):
            self.crop_drag(event)
            del self.crop_origin
            if self.project.crop[2]-self.project.crop[0] < 0.01 or self.project.crop[3]-self.project.crop[1] < 0.01:
                self.project.crop = [0.05, 0.70, 0.95, 0.97]
                self.draw_crop()
            self.dirty = True

    def start_ocr(self):
        if not self.project.video:
            raise ValueError("Выберите видео.")
        self.stop_video()
        self.commit_editor()
        self.sync_ocr()
        if self.project.cues and not messagebox.askyesno("Распознавание", "Заменить реплики внутри выбранного диапазона? Реплики вне диапазона сохранятся.", parent=self):
            return
        self.project.validate()
        project = copy.deepcopy(self.project)
        stats_ocr = {}
        interval = float(self.interval.get().replace(",", "."))

        def done(cues):
            end = project.ocr_end if project.ocr_end is not None else project.duration
            outside = [cue for cue in project.cues if cue.end <= project.ocr_start or cue.start >= end]
            cues, cast, stats = cast_dialogue(cues, project)
            self.project = cast
            self.project.cues = sorted(outside+cues, key=lambda cue: cue.start)
            self.current_index = None
            self.dirty = True
            self.refresh_speakers()
            self.refresh_table()
            elapsed = stats_ocr.get('elapsed_seconds',0)
            self.status.set(f"OCR: {len(cues)} реплик за {elapsed:.1f} с · схлопнуто дублей: {stats['merged']} · кадров нейросетью: {stats_ocr.get('recognized',0)} · кэш/повторы: {stats_ocr.get('cache_hits',0)+stats_ocr.get('reused',0)} · новых имён: {len(stats['unknown'])}.")
            if self.project.llm_after_ocr and cues:
                indices = [i for i,c in enumerate(self.project.cues) if c.start < end and c.end > project.ocr_start]
                self.start_final_llm(indices)
        self.task(lambda cancel, progress: recognize(project.video, project.crop, interval, cancel, progress,
            start=project.ocr_start, end=project.ocr_end, pattern=project.ocr_pattern, color=project.ocr_color,
            tolerance=project.ocr_tolerance, text_pattern=project.ocr_text_pattern, use_cache=project.ocr_cache,
            reuse_frames=project.ocr_cache, stats=stats_ocr,mode=project.ocr_mode,engine_pool=self.ocr_pool), done)

    def refresh_table(self, selected=None):
        if hasattr(self, "table_timer"):
            self.after_cancel(self.table_timer)
        self.refreshing = True
        self.table.delete(*self.table.get_children())
        cues = self.project.cues
        generation = object()
        self.table_generation = generation
        self.count_label.configure(text=f"{len(cues)} реплик · желтым: проверьте OCR, персонажа или границы")
        def batch(offset=0):
            if self.table_generation is not generation:
                return
            for index in range(offset, min(offset+200, len(cues))):
                cue = cues[index]
                self.table.insert("", "end", iid=str(index), values=(index+1, timestamp(cue.start), timestamp(cue.end), cue.speaker, cue.text.replace("\n", " / ")),
                                  tags=("review",) if cue.confidence < .85 else ())
            if offset+200 < len(cues):
                self.table_timer = self.after(5, lambda: batch(offset+200))
            else:
                self.refreshing = False
                if selected is not None and 0 <= selected < len(cues):
                    self.table.selection_set(str(selected))
                    self.table.see(str(selected))
        batch()

    def select_cue(self, event=None):
        if self.refreshing or self.busy:
            return
        selection = self.table.selection()
        if not selection:
            return
        new_index = int(selection[0])
        if self.current_index is not None and new_index != self.current_index:
            try:
                self.commit_editor()
            except ValueError as error:
                self.table.selection_set(str(self.current_index))
                messagebox.showerror("Реплика", str(error), parent=self)
                return
        self.current_index = new_index
        cue = self.project.cues[new_index]
        self.start_time.set(timestamp(cue.start))
        self.end_time.set(timestamp(cue.end))
        self.cue_speaker.set(cue.speaker)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", cue.text)
        self.delivery.set(DELIVERIES[cue.delivery])
        self.delivery_note_label.configure(text=cue.delivery_note[:250])
        self.raw_label.configure(text=f"Исходный OCR: {cue.source_text[:250]}" if cue.source_text else "", foreground="#f4c578" if cue.confidence < .85 else MUTED)
        self.position.set(cue.start)
        self.seek()

    def commit_editor(self):
        if self.current_index is None:
            return
        old = self.project.cues[self.current_index]
        delivery = next(key for key,label in DELIVERIES.items() if label == self.delivery.get())
        cue = replace(old,start=parse_time(self.start_time.get()),end=parse_time(self.end_time.get()),
                      text=self.text.get("1.0", "end-1c").strip(),speaker=self.cue_speaker.get(),delivery=delivery)
        cue.validate()
        if cue != old:
            self.project.cues[self.current_index] = cue
            self.dirty = True
            self.table.item(str(self.current_index), values=(self.current_index+1, timestamp(cue.start), timestamp(cue.end), cue.speaker, cue.text.replace("\n", " / ")))

    def apply_cue(self):
        self.commit_editor()
        if self.current_index is not None:
            self.project.cues[self.current_index].confidence = 1.0
            self.table.item(str(self.current_index), tags=())
            self.dirty = True
        self.status.set("Изменения реплики применены.")

    def open_llm(self):
        self.commit_editor()
        LlmDialog(self)

    def open_voice_lab(self):
        from voice_lab.ui import VoiceLab
        self.commit_editor()
        VoiceLab(self)

    def auto_build_voices(self):
        from voice_lab.autobuild import launch
        self.commit_editor();self.sync_settings()
        if not self.project.video or not self.project.cues:
            raise ValueError('Выберите видео и сначала получите / импортируйте реплики с персонажами.')
        self.engine_pool.close()
        launch(copy.deepcopy(self.project))
        self.status.set('Автосборка запущена в отдельной консоли. Перед заменой создаётся бэкап; успешные персонажи пропускаются на следующих видео.')

    def start_final_llm(self, indices):
        from .finalize import finalize_subtitles
        from .final_ui import apply_final_result
        if self.busy:
            return
        self.commit_editor()
        project = copy.deepcopy(self.project)
        def operation(cancel,progress):
            self.engine_pool.close()
            return finalize_subtitles(project,indices,cancel,progress)
        self.task(operation,lambda result:apply_final_result(self,result))

    def configure_collapse(self):
        from .duplicates_ui import DuplicateDialog
        self.commit_editor()
        DuplicateDialog(self)

    def collapse_cues(self, *, max_gap=None, time_range=None):
        self.commit_editor()
        gap = self.project.duplicate_gap if max_gap is None else max_gap
        result, removed = collapse_duplicates(self.project.cues, max_gap=gap, time_range=time_range)
        if self.project.duplicate_gap != gap:
            self.project.duplicate_gap = gap
            self.dirty = True
        if removed:
            before = copy.deepcopy(self.project.cues)
            self.project.cues = result
            self.llm_undo = (before, fingerprint(self.project))
            self.current_index = None
            self.dirty = True
            self.refresh_table(0 if result else None)
        self.status.set(f'Схлопнуто дублей: {removed}. Осталось реплик: {len(result)}. Отмена — «Откат правок».')

    def undo_llm(self):
        self.commit_editor()
        if self.llm_undo is None:
            raise ValueError('Нет LLM-правок или схлопывания дублей для отката.')
        before,expected = self.llm_undo
        if fingerprint(self.project) != expected:
            raise ValueError('После обработки реплики были изменены. Общий откат заменил бы эти изменения; используйте сохранённый проект или исправьте нужные реплики вручную.')
        self.project.cues = before
        if self.project.llm_final_log.get('after_fingerprint') == expected:
            self.project.llm_final_log['undone'] = True
        self.llm_undo = None
        self.current_index = None
        self.dirty = True
        self.refresh_table(0 if before else None)
        self.status.set('Последняя обработка реплик отменена.')

    def add_cue(self):
        self.commit_editor()
        start = self.position.get()
        self.project.cues.append(Cue(start, start+3, "Новая реплика", self.speaker_list.get() or "Диктор"))
        self.current_index = None
        self.dirty = True
        self.refresh_table(len(self.project.cues)-1)

    def delete_cue(self):
        if self.current_index is None:
            return
        del self.project.cues[self.current_index]
        self.current_index = None
        self.dirty = True
        self.text.delete("1.0", "end")
        self.refresh_table()

    def refresh_speakers(self):
        names = list(self.project.voices)
        self.speaker_list["values"] = names
        self.cue_speaker["values"] = names
        if self.speaker_list.get() not in names:
            self.speaker_list.set(names[0] if names else "")
        self.show_voice()

    def show_voice(self):
        speaker = self.speaker_list.get()
        self.voice_list.set(VOICES.get(self.project.voices.get(speaker), ""))
        self.ref_label.configure(text=self.project.references.get(speaker, "Не назначен"))
        self.gender.set({"male": "Мужской", "female": "Женский"}.get(self.project.genders.get(speaker), "Не определён"))
        self.aliases_text.set("; ".join(self.project.aliases.get(speaker, [])))
        self.f5_list.set(self.project.f5_voices.get(speaker, ""))

    def add_speaker(self):
        name = simpledialog.askstring("Персонаж", "Имя персонажа:", parent=self)
        if name and name.strip():
            name = name.strip()
            if name not in self.project.voices:
                assign_from_pool(self.project, name, "unknown")
                self.project.genders[name] = "unknown"
            self.speaker_list.set(name)
            self.refresh_speakers()
            self.dirty = True

    def assign_voice(self, event=None):
        if self.busy:
            return
        voice = next(key for key, value in VOICES.items() if value == self.voice_list.get())
        self.project.voices[self.speaker_list.get()] = voice
        self.dirty = True

    def available_f5(self):
        folder = Path(self.project.f5_source) / "models" / "f5-russian" / "voices"
        return sorted(path.stem for path in folder.glob("*.json") if path.with_suffix(".wav").is_file())

    def assign_f5(self, event=None):
        if not self.busy:
            self.project.f5_voices[self.speaker_list.get()] = self.f5_list.get()
            self.dirty = True

    def character_changed(self, event=None):
        if self.busy:
            return
        speaker = self.speaker_list.get()
        self.project.genders[speaker] = {"Мужской": "male", "Женский": "female"}.get(self.gender.get(), "unknown")
        self.project.aliases[speaker] = [value.strip() for value in self.aliases_text.get().split(";") if value.strip()]
        self.dirty = True

    def assign_pool(self):
        self.character_changed()
        name = self.speaker_list.get()
        assign_from_pool(self.project, name, self.project.genders.get(name, "unknown"))
        self.show_voice()
        self.dirty = True

    def choose_f5_source(self):
        source = filedialog.askdirectory(title="Папка Overvoice с .venv и models/f5-russian")
        if source:
            self.project.f5_source = source
            self.f5_list["values"] = self.available_f5()
            self.dirty = True

    def configure_pools(self):
        name = ["piper", "xtts", "f5", "cosyvoice"][self.engine.current()]
        if name in ("xtts", "cosyvoice"):
            raise ValueError("Для XTTS / CosyVoice назначайте образцы персонажам. CosyVoice также использует назначенные профили Overvoice; их пулы настраиваются в режиме F5.")
        choices = list(VOICES) if name == "piper" else self.available_f5()
        target = self.project.voice_pools if name == "piper" else self.project.f5_pools
        if not choices:
            raise ValueError("Нет установленных голосов выбранного движка.")
        window = tk.Toplevel(self)
        window.title(f"Пулы голосов · {name.upper()}")
        window.geometry("800x550")
        window.configure(bg=BG)
        ttk.Label(window, text="Выберите несколько голосов. Новое имя получает постоянный голос из подходящего пула.", wraplength=750).pack(padx=18, pady=14)
        body = ttk.Frame(window)
        body.pack(fill="both", expand=True, padx=16)
        lists = {}
        for gender, title in [("male", "Мужской пул"), ("female", "Женский пул")]:
            frame = ttk.Frame(body)
            frame.pack(side="left", fill="both", expand=True, padx=5)
            ttk.Label(frame, text=title).pack(anchor="w", pady=5)
            listing = tk.Listbox(frame, selectmode="multiple", exportselection=False, bg=PANEL, fg=TEXT, selectbackground="#2a5b52", relief="flat")
            listing.pack(side="left", fill="both", expand=True)
            scroll = ttk.Scrollbar(frame, command=listing.yview)
            scroll.pack(side="right", fill="y")
            listing.configure(yscrollcommand=scroll.set)
            for index, choice in enumerate(choices):
                listing.insert("end", VOICES.get(choice, choice))
                if choice in target.get(gender, []):
                    listing.selection_set(index)
            lists[gender] = listing
        def save():
            selected = {gender: [choices[index] for index in listing.curselection()] for gender, listing in lists.items()}
            if not all(selected.values()):
                messagebox.showerror("Пулы", "Оставьте хотя бы один голос в каждом пуле.", parent=window)
                return
            target.update(selected)
            self.dirty = True
            window.destroy()
        ttk.Button(window, text="Сохранить пулы", command=save).pack(pady=14)
        window.transient(self)
        window.grab_set()

    def assign_reference(self):
        path = filedialog.askopenfilename(title="Голосовой референс", filetypes=[("WAV", "*.wav")])
        if path:
            self.project.references[self.speaker_list.get()] = path
            self.dirty = True
            self.show_voice()

    def require_cue(self):
        self.commit_editor()
        if self.current_index is None:
            raise ValueError("Выберите реплику в таблице.")
        return copy.deepcopy(self.project.cues[self.current_index])

    def reference_from_cue(self):
        cue = self.require_cue()
        if not self.project.video or self.track.current() < 0:
            raise ValueError("Выберите видео и дорожку с речью.")
        speaker = self.speaker_list.get()
        path = ROOT / "models" / "references" / f"{uuid.uuid4().hex}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        video, track = self.project.video, self.project.audio_track

        def done(result):
            self.project.references[speaker] = str(path)
            self.dirty = True
            self.show_voice()
            self.status.set(f"Референс назначен: {speaker}. Для XTTS желательно 6–15 секунд чистой речи.")
        self.task(lambda cancel, progress: extract_reference(video, track, path, cancel, cue.start, min(15, cue.end-cue.start)), done)

    def listen_reference(self):
        self.stop_video()
        self.commit_editor()
        if not self.project.video or self.track.current() < 0:
            raise ValueError("В видео нет выбранной аудиодорожки.")
        start = self.position.get()
        duration = min(8, self.project.duration-start)
        if self.current_index is not None:
            cue = self.project.cues[self.current_index]
            start, duration = cue.start, cue.end-cue.start
        winsound.PlaySound(None, 0)
        video, track = self.project.video, self.project.audio_track
        self.task(lambda cancel, progress: extract_reference(video, track, self.preview, cancel, start, duration),
                  lambda result: winsound.PlaySound(str(self.preview), winsound.SND_FILENAME | winsound.SND_ASYNC))

    def stop_video(self):
        self.playing = False
        self.preview_epoch += 1
        if hasattr(self, "video_timer"):
            self.after_cancel(self.video_timer)
            del self.video_timer
        winsound.PlaySound(None, 0)

    def play_video(self, start=None):
        if self.capture is None:
            raise ValueError("Выберите видео.")
        self.stop_video()
        start = self.position.get() if start is None else start
        if self.loop_preview.get() and not self.range_start.get() <= start < self.range_end.get():
            start = self.range_start.get()
        boundary = min(self.project.duration, self.range_end.get()) if self.loop_preview.get() else self.project.duration
        end = min(start+15, boundary)
        if end <= start:
            return
        video, track = self.project.video, self.project.audio_track

        def begin(result):
            self.playing = True
            self.play_origin = time.monotonic()
            self.play_start, self.play_end = start, end
            if self.track.current() >= 0:
                winsound.PlaySound(str(self.preview), winsound.SND_FILENAME | winsound.SND_ASYNC)
            self.video_tick()
        if self.track.current() >= 0:
            self.task(lambda cancel, progress: extract_reference(video, track, self.preview, cancel, start, end-start), begin)
        else:
            begin(None)

    def video_tick(self):
        if not self.playing:
            return
        position = self.play_start + time.monotonic() - self.play_origin
        if position >= self.play_end:
            next_start = self.play_end if self.play_end < self.range_end.get()-.05 else self.range_start.get()
            repeat = self.loop_preview.get()
            self.stop_video()
            if repeat:
                self.play_video(start=next_start)
            return
        self.position.set(position)
        self.position_label.configure(text=timestamp(position))
        self.show_frame()
        self.video_timer = self.after(50, self.video_tick)

    def preview_cue(self, force=False):
        self.stop_video()
        cue = self.require_cue()
        self.sync_settings()
        project = copy.deepcopy(self.project)
        def operation(cancel, progress):
            progress(0, "Подготовка озвучки выбранной реплики…")
            raw, fit = Path(self.scratch.name)/"raw.wav", Path(self.scratch.name)/"fit.wav"
            source, style = None, None
            if project.follow_reference and project.video:
                source = Path(self.scratch.name)/"cue-source.wav"
                extract_reference(project.video, project.audio_track, source, cancel, cue.start, cue.end-cue.start)
                if project.engine in ("xtts", "cosyvoice"):
                    style = source
            verification={}
            hit = synthesize_cached(project, cue, raw, cancel, pool=self.engine_pool, force=force, style=style,
                                    allow_unverified=True,verification=verification)
            slot,_ = speech_window(project,cue)
            fitted, factor, offset, gain = fit_with_reference(raw, fit, slot, project.max_speed, cancel, source,
                                                            natural=project.natural_timing)
            if offset:
                fitted = np.concatenate((np.zeros(round(offset*SAMPLE_RATE), dtype=np.float32), fitted*gain))
            else:
                fitted = fitted*gain
            with wave.open(str(self.preview), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE)
                wav.writeframes((np.clip(fitted,-1,1)*32767).astype("<i2").tobytes())
            return hit,verification.get('warning','')
        def done(result):
            hit,warning=result
            winsound.PlaySound(str(self.preview), winsound.SND_FILENAME | winsound.SND_ASYNC)
            self.status.set(warning or ("Озвучка из кэша." if hit else "Реплика создана и сохранена в кэш."))
        self.task(operation, done)

    def jump_to_cue(self):
        cue = self.require_cue()
        self.notebook.select(0)
        self.video_panel.master.yview_moveto(0)
        self.position.set(cue.start)
        self.seek()

    def cue_to_range(self):
        cue = self.require_cue()
        self.range_start.set(cue.start)
        self.range_end.set(cue.end)
        self.change_range("От")
        self.timeline.zoom_range()
        self.jump_to_cue()

    def open_samples(self):
        SampleLibrary(self, self.speaker_list.get())

    def samples_from_cue(self):
        cue = self.require_cue()
        self.speaker_list.set(cue.speaker)
        self.show_voice()
        dialog = SampleLibrary(self, cue.speaker)
        dialog.transcript.insert("1.0", cue.text)

    def release_engines(self):
        def release(cancel,progress):
            self.engine_pool.close()
            self.ocr_pool.clear()
        self.task(release,
                  lambda result: self.status.set("Модели выгружены из памяти. Голоса и кэш сохранены."))

    def open_cache(self):
        CacheDialog(self)

    def import_srt(self):
        path = filedialog.askopenfilename(filetypes=[("SubRip", "*.srt")])
        if path:
            cues = read_srt(Path(path))
            if self.project.cues and not messagebox.askyesno("Импорт SRT", "Заменить текущие реплики?", parent=self):
                return
            cues, self.project, stats = cast_dialogue(cues, self.project)
            self.project.cues = cues
            self.current_index = None
            self.dirty = True
            self.refresh_speakers()
            self.refresh_table()

    def export_srt(self):
        self.commit_editor()
        path = filedialog.asksaveasfilename(defaultextension=".srt", initialfile="subtitles.ru.srt", filetypes=[("SubRip", "*.srt")])
        if path:
            write_srt(self.project.cues, Path(path))
            self.status.set(f"Субтитры сохранены: {path}")

    def save_project(self):
        self.commit_editor()
        self.sync_settings()
        path = self.project_path or filedialog.asksaveasfilename(defaultextension=".dub.json", initialfile="project.dub.json", filetypes=[("Дубль", "*.dub.json")])
        if not path:
            return False
        self.project.save(Path(path))
        self.project_path = path
        self.dirty = False
        self.status.set(f"Проект сохранен: {path}")
        return True

    def discard_or_save(self):
        self.commit_editor()
        if not self.dirty:
            return True
        result = messagebox.askyesnocancel("Проект", "Сохранить изменения проекта?", parent=self)
        return False if result is None else self.save_project() if result else True

    def open_project(self):
        self.stop_video()
        if not self.discard_or_save():
            return
        path = filedialog.askopenfilename(filetypes=[("Дубль", "*.dub.json")])
        if not path:
            return
        project = Project.load(Path(path))
        if project.video and not Path(project.video).is_file():
            replacement = filedialog.askopenfilename(title="Исходное видео перемещено. Найдите файл", filetypes=[("Все файлы", "*.*")])
            if not replacement:
                return
            project.video = replacement
        self.capture = project.video or None
        self.displayed_position, self.displayed_source = None, None
        load_library(project)
        sync_shared_library(project)
        self.project, self.project_path = project, path
        self.llm_undo = None
        self.current_index, self.dirty = None, False
        self.engine.current({"piper": 0, "xtts": 1, "f5": 2, "cosyvoice": 3}.get(project.engine, 0))
        self.follow.set(project.follow_reference)
        self.export_selection.set(project.export_selection)
        self.max_speed.set(str(project.max_speed))
        self.natural_timing.set(project.natural_timing)
        self.verify_speech.set(project.verify_speech)
        self.allow_cross_language.set(project.allow_cross_language_reference)
        self.timing_extra.set(str(project.timing_extra))
        self.refresh_speakers()
        self.f5_list["values"] = self.available_f5()
        self.refresh_table()
        if project.video:
            self.load_video_ui()
        else:
            self.canvas.delete("all")
            self.video_label.configure(text="Видео не выбрано")
            self.track["values"] = []
            self.track.set("")

    def export(self):
        self.commit_editor()
        self.sync_settings()
        parent = filedialog.askdirectory(title="Папка для экспорта")
        if not parent:
            return
        project = copy.deepcopy(self.project)
        destination = Path(parent) / f"dub-{datetime.now():%Y%m%d-%H%M%S}"
        stems = self.stems.get()
        selection = (project.ocr_start, project.ocr_end or project.duration) if project.export_selection else None

        def done(result):
            summary=json.loads((Path(result)/'export.json').read_text(encoding='utf-8'))
            count=summary.get('speech_review_count',0);missing=summary.get('missing_speech_count',0)
            label=f'Экспорт с пропусками ({missing}) · missing-speech.srt' if missing else 'Готово'
            self.status.set(f"{label}: {result}"+(f' · Проверьте {count} реплик: speech-review.json и timing.csv' if count else ''))
            os.startfile(str(result))
        self.task(lambda cancel, progress: export_project(project, destination, cancel, progress,
            max_speed=project.max_speed, stems=stems, follow_reference=project.follow_reference, engine_name=project.engine, pool=self.engine_pool,
            selection=selection), done)

    def close(self):
        if self.busy:
            self.cancel.set()
            self.status.set("Отмена операции… Дождитесь остановки, затем закройте окно.")
            return
        try:
            if not self.discard_or_save():
                return
        except ValueError as error:
            messagebox.showerror("Проект", str(error), parent=self)
            return
        self.stop_video()
        self.scratch.cleanup()
        self.destroy()

    def destroy(self):
        self.stop_video()
        if hasattr(self, "poll_timer"):
            self.after_cancel(self.poll_timer)
        if self.frame_request_timer is not None:
            self.after_cancel(self.frame_request_timer)
        if hasattr(self, "table_timer"):
            self.after_cancel(self.table_timer)
        if self.decoder is not None:
            self.decoder.close()
            self.decoder = None
        super().destroy()
        self.engine_pool.close()
        self.ocr_pool.clear()


def main():
    Studio().mainloop()
