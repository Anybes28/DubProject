"""Reference library UI and explicit dataset/training jobs."""
import copy
from datetime import datetime
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import winsound

from .samples import add_sample, export_dataset, save_library, save_voice_profiles
from .training import run_training


class SampleLibrary(tk.Toplevel):
    def __init__(self, app, speaker, *, autosave=True, on_change=None):
        super().__init__(app)
        self.app, self.speaker = app, speaker
        self.autosave,self.on_change=autosave,on_change
        self.title(f"Образцы голоса · {speaker}")
        self.geometry("1000x800")
        self.configure(bg="#10151f")
        self.transient(app)
        self.selected = None
        head = ttk.Frame(self, padding=14)
        head.pack(fill="x")
        ttk.Label(head, text=f"{speaker} · накопительная библиотека образцов", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        ttk.Label(head, text="Точная расшифровка должна совпадать со звуком. Русский перевод английской реплики не является её расшифровкой.", wraplength=950).pack(anchor="w", pady=7)
        body = ttk.Frame(self, padding=(14, 0))
        body.pack(fill="both", expand=True)
        self.table = ttk.Treeview(body, columns=("state", "duration", "language", "emotion", "quality", "text"), show="headings", height=8)
        for key, title, width in [("state", "Вкл.", 45), ("duration", "Сек.", 50), ("language", "Язык", 60), ("emotion", "Подача", 100), ("quality", "Оценка", 65), ("text", "Точная расшифровка", 520)]:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, stretch=key == "text")
        self.table.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(body, command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind("<<TreeviewSelect>>", self.select)
        editor = ttk.Frame(self, padding=14)
        editor.pack(fill="x", side="bottom", before=body)
        self.transcript = tk.Text(editor, height=4, wrap="word", bg="#192230", fg="#edf1f7", insertbackground="white", font=("Segoe UI", 11))
        self.transcript.pack(fill="x")
        row = ttk.Frame(editor)
        row.pack(fill="x", pady=8)
        self.language, self.emotion, self.quality = tk.StringVar(value="ru"), tk.StringVar(value="neutral"), tk.IntVar(value=3)
        for title, variable, values, width in [("Язык", self.language, ["ru", "en", "it", "es", "de", "pt", "ja", "other"], 7), ("Подача", self.emotion, ["neutral", "question", "happy", "sad", "angry", "whisper"], 12), ("Оценка", self.quality, [1,2,3,4,5], 5)]:
            ttk.Label(row, text=title).pack(side="left", padx=(0, 5))
            ttk.Combobox(row, state="readonly", textvariable=variable, values=values, width=width).pack(side="left", padx=(0, 14))
        self.enabled, self.verified = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
        ttk.Checkbutton(editor, text="Расшифровка подтверждена (ручная / автоматическая проверка); проверьте чистоту речи", variable=self.verified).pack(anchor="w", pady=4)
        ttk.Checkbutton(editor, text="Использовать образец при подборе и в датасете", variable=self.enabled).pack(anchor="w")
        self.info = ttk.Label(editor, text="Добавляйте проверенные фрагменты по 1–30 секунд. Для референса обычно полезнее несколько чистых фрагментов.", wraplength=950)
        self.info.pack(anchor="w", pady=7)
        controls = ttk.Frame(editor)
        controls.pack(fill="x", pady=4)
        for title, method in [("Добавить диапазон видео", lambda: self.add_video(False)), ("Добавить реплику", lambda: self.add_video(True)), ("Добавить WAV…", self.add_wav)]:
            ttk.Button(controls, text=title, command=lambda method=method: app.safe(method)).pack(side="left", padx=(0, 7))
        controls = ttk.Frame(editor)
        controls.pack(fill="x", pady=4)
        for title, method in [("Слушать образец", self.listen), ("Сохранить правки", self.save), ("Использовать этот", self.activate), ("Автоподбор", self.automatic), ("Убрать из списка", self.remove)]:
            ttk.Button(controls, text=title, command=lambda method=method: app.safe(method)).pack(side="left", padx=(0, 5))
        controls = ttk.Frame(editor)
        controls.pack(fill="x", pady=10)
        ttk.Button(controls, text="Экспорт датасета…", command=lambda: app.safe(self.dataset)).pack(side="left")
        ttk.Button(controls, text="Дообучить F5 в отдельном окружении…", command=lambda: app.safe(self.training)).pack(side="right")
        ttk.Label(editor, text="Piper использует стандартные голоса. F5 / CosyVoice выбирают один образец; XTTS использует до трёх.\nДообучение F5 меняет веса и требует отдельного PyTorch-окружения и исходного checkpoint, а не Vulkan .tmod.", wraplength=950).pack(anchor="w")
        self.refresh()

    def samples(self):
        return self.app.project.voice_samples.setdefault(self.speaker, [])

    def refresh(self):
        if not self.winfo_exists():
            return
        self.table.delete(*self.table.get_children())
        for sample in self.samples():
            self.table.insert("", "end", iid=sample["id"], values=("✓" if sample.get("enabled") else "—", f"{sample.get('duration',0):.1f}", sample.get("language", "ru"), sample.get("emotion", "neutral"), sample.get("quality", 3), sample["text"]))
        self.info.configure(text=f"Образцов: {len(self.samples())}. Выбор: {self.app.project.sample_selection.get(self.speaker, 'auto')}.")

    def select(self, event=None):
        selection = self.table.selection()
        if not selection:
            return
        self.selected = selection[0]
        sample = self.current()
        self.transcript.delete("1.0", "end")
        self.transcript.insert("1.0", sample["text"])
        self.language.set(sample.get("language", "ru"))
        self.emotion.set(sample.get("emotion", "neutral"))
        self.quality.set(sample.get("quality", 3))
        self.enabled.set(sample.get("enabled", True))
        self.verified.set(sample.get("verified", False))
        self.info.configure(text=f"{sample['path']} · {sample.get('rms_db',0):.1f} dB · клиппинг {sample.get('clipping',0):.1%}")

    def current(self):
        sample = next((sample for sample in self.samples() if sample["id"] == self.selected), None)
        if sample is None:
            raise ValueError("Выберите образец.")
        return sample

    def persist(self):
        from types import SimpleNamespace
        if self.autosave:
            save_library(SimpleNamespace(voice_samples={self.speaker:self.samples()}))
        if self.on_change:self.on_change(self.speaker)
        self.app.dirty = True

    def add_video(self, from_cue):
        if not self.app.project.video or self.app.track.current() < 0:
            raise ValueError("Выберите видео и дорожку с речью.")
        if from_cue:
            cue = self.app.require_cue()
            start, end = cue.start, cue.end
        else:
            start, end = self.app.range_start.get(), self.app.range_end.get()
        self.add(self.app.project.video, self.app.project.audio_track, start, end)

    def add_wav(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("Аудио", "*.wav *.flac *.mp3 *.m4a"), ("Все файлы", "*.*")])
        if path:
            self.add(path, 0, 0, None)

    def add(self, source, track, start, end):
        text = self.transcript.get("1.0", "end-1c").strip()
        options = dict(track=track, start=start, end=end, language=self.language.get(), emotion=self.emotion.get(), verified=self.verified.get())
        def done(sample):
            self.samples().append(sample)
            self.persist()
            if self.winfo_exists():
                self.selected = sample["id"]
                self.refresh()
                self.table.selection_set(sample["id"])
            self.app.status.set(f"Образец добавлен в библиотеку: {self.speaker}.")
        self.app.task(lambda cancel, progress: add_sample(self.speaker, source, text, cancel, progress, **options), done)

    def listen(self):
        sample = self.current()
        self.app.stop_video()
        winsound.PlaySound(sample["path"], winsound.SND_FILENAME | winsound.SND_ASYNC)

    def save(self):
        sample = self.current()
        text = self.transcript.get("1.0", "end-1c").strip()
        if not text:
            raise ValueError("Расшифровка пуста.")
        sample.update(text=text, language=self.language.get(), emotion=self.emotion.get(), quality=self.quality.get(), enabled=self.enabled.get(), verified=self.verified.get())
        if self.verified.get():sample['verification']='manual'
        self.persist()
        self.refresh()

    def activate(self):
        sample = self.current()
        if not sample.get("enabled") or not sample.get("verified"):
            raise ValueError("Сначала проверьте и включите образец.")
        self.app.project.sample_selection[self.speaker] = sample["id"]
        variant=sample.get('variant_profile')
        if variant:self.app.project.voice_variant_selection[self.speaker]=variant
        else:self.app.project.voice_variant_selection.pop(self.speaker,None)
        if self.autosave:save_voice_profiles(self.app.project,[self.speaker])
        self.persist()
        self.refresh()

    def automatic(self):
        self.app.project.sample_selection[self.speaker] = "auto"
        self.persist()
        self.refresh()

    def remove(self):
        sample = self.current()
        self.samples().remove(sample)
        if self.app.project.sample_selection.get(self.speaker) == sample["id"]:
            self.app.project.sample_selection[self.speaker] = "auto"
        self.selected = None
        self.persist()
        self.refresh()

    def dataset(self):
        parent = filedialog.askdirectory(parent=self, title="Папка для нового датасета")
        if not parent:
            return
        destination = Path(parent)/f"dataset-{datetime.now():%Y%m%d-%H%M%S}"
        project = copy.deepcopy(self.app.project)
        self.app.task(lambda cancel, progress: export_dataset(project, self.speaker, destination, cancel, progress),
                      lambda result: self.app.status.set(f"Датасет готов: {result}"))

    def training(self):
        TrainingDialog(self.app, self.speaker)


class TrainingDialog(tk.Toplevel):
    def __init__(self, app, speaker):
        super().__init__(app)
        self.app, self.speaker = app, speaker
        self.title("Локальное дообучение F5")
        self.geometry("780x590")
        self.configure(bg="#10151f")
        self.variables = {}
        ttk.Label(self, text="Отдельный PyTorch-процесс. Текущие голоса и Vulkan-модель сохраняются.", wraplength=730).pack(anchor="w", padx=18, pady=14)
        for key, title, folder in [("python", "Python с установленным официальным f5-tts и PyTorch", False), ("checkpoint", "Исходный русский checkpoint (.pt / .safetensors)", False), ("vocab", "Точный vocab.txt исходной модели", False), ("dataset", "Экспортированный датасет с manifest.json", True), ("output_parent", "Папка для нового запуска обучения", True)]:
            ttk.Label(self, text=title).pack(anchor="w", padx=18, pady=(8, 2))
            row = ttk.Frame(self)
            row.pack(fill="x", padx=18)
            variable = tk.StringVar()
            if key == "python":
                candidate = Path(__file__).resolve().parents[2]/".venv-training"/"Scripts"/"python.exe"
                if candidate.is_file():
                    variable.set(str(candidate))
            self.variables[key] = variable
            ttk.Entry(row, textvariable=variable).pack(side="left", fill="x", expand=True)
            def choose(variable=variable, folder=folder):
                path = filedialog.askdirectory(parent=self) if folder else filedialog.askopenfilename(parent=self)
                if path:
                    variable.set(path)
            ttk.Button(row, text="…", width=4, command=choose).pack(side="right")
        row = ttk.Frame(self)
        row.pack(fill="x", padx=18, pady=14)
        for key, title, values, default in [("architecture", "Архитектура", ["F5TTS_Base", "F5TTS_v1_Base"], "F5TTS_Base"), ("device", "Устройство", ["cpu", "auto"], "cpu")]:
            ttk.Label(row, text=title).pack(side="left", padx=(0, 5))
            self.variables[key] = tk.StringVar(value=default)
            ttk.Combobox(row, textvariable=self.variables[key], state="readonly", values=values, width=17).pack(side="left", padx=(0, 12))
        row = ttk.Frame(self)
        row.pack(fill="x", padx=18)
        for key, title, default in [("epochs", "Эпохи", "10"), ("learning_rate", "Learning rate", "0.00001")]:
            ttk.Label(row, text=title).pack(side="left", padx=(0, 5))
            self.variables[key] = tk.StringVar(value=default)
            ttk.Entry(row, textvariable=self.variables[key], width=12).pack(side="left", padx=(0, 18))
        ttk.Label(self, text="AMD/Vulkan в Vox ускоряет синтез. Этот тренер использует PyTorch; auto доступен только при поддержке GPU выбранным окружением.\nРезультат — checkpoint. Для подключения к Vox понадобится отдельная проверенная конвертация.", wraplength=730).pack(anchor="w", padx=18, pady=12)
        ttk.Button(self, text="Начать дообучение", command=lambda: app.safe(self.start)).pack(pady=5)

    def start(self):
        job = {key: variable.get() for key, variable in self.variables.items()}
        parent = job.pop("output_parent")
        if not parent:
            raise ValueError("Выберите папку для результата.")
        job["output"] = str(Path(parent)/f"training-{datetime.now():%Y%m%d-%H%M%S}")
        self.app.task(lambda cancel, progress: run_training(job, cancel, progress),
                      lambda result: self.app.status.set(f"Дообучение завершено: {result}"))
