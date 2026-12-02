from __future__ import annotations

from collections import Counter, OrderedDict
from difflib import SequenceMatcher
from pathlib import Path
import re
import math
import hashlib
import subprocess
import tempfile
import threading
import time as clock
import sqlite3

import cv2
import numpy as np

from .media import FFMPEG, HIDDEN, check_cancel
from .cache import TextCache, digest, revision
from .project import Cue

ROOT = Path(__file__).resolve().parents[2]
OCR_DIR = ROOT / "models" / "ocr"


def make_engine(mode="subtitle"):
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

    paths = [OCR_DIR / "det.onnx", OCR_DIR / "rec.onnx"]
    if not all(path.is_file() for path in paths):
        raise ValueError("Сначала запустите «Установить модели». OCR-модели отсутствуют.")
    return RapidOCR(params={
        "Global.use_cls": False,
        "Global.log_level": "warning",
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV4,
        "Det.model_type": ModelType.MOBILE,
        "Det.model_path": str(paths[0]),
        # A subtitle ROI is a wide strip, not a document page. The default
        # min-side=736 can inflate it to thousands of pixels in width.
        "Det.limit_type": "max" if mode == "subtitle" else "min",
        "Det.limit_side_len": 4096 if mode == "subtitle" else 736,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.lang_type": LangRec.CYRILLIC,
        "Rec.model_path": str(paths[1]),
        "EngineConfig.onnxruntime.intra_op_num_threads": 6,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    })


class OcrEnginePool:
    def __init__(self):
        self.engines = {}

    def get(self,mode):
        if mode not in self.engines:
            self.engines[mode] = make_engine(mode)
        return self.engines[mode]

    def clear(self):
        self.engines.clear()


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def similar(a, b):
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return a == b
    # Short distinct words should never be collapsed by fuzzy matching.
    return a == b or (min(len(a), len(b)) >= 15 and SequenceMatcher(None, a, b).ratio() >= 0.92)


class SubtitleCollector:
    """Place transitions between sample timestamps; retain most frequent spelling."""

    def __init__(self):
        self.cues = []
        self.start = 0.0
        self.previous_time = None
        self.variants = []

    def add(self, time, text, confidence):
        text = text.strip()
        previous = self.variants[-1][0] if self.variants else ""
        boundary = time if self.previous_time is None else (self.previous_time + time) / 2
        if not similar(previous, text):
            self.flush(boundary)
            self.start = boundary
        if text:
            self.variants.append((text, confidence))
        self.previous_time = time

    def flush(self, end):
        if self.variants and end > self.start:
            counts = Counter(text for text, _ in self.variants)
            text = max(counts, key=lambda value: (counts[value], max(c for t, c in self.variants if t == value)))
            confidence = float(np.mean([c for t, c in self.variants if t == text]))
            self.cues.append(Cue(self.start, end, text, confidence=confidence))
        self.variants = []

    def finish(self, end):
        self.flush(end)
        return [cue for cue in self.cues if cue.end - cue.start >= 0.15]


def filter_image(region, pattern="all", color=None, tolerance=70):
    if pattern == "all":
        return region
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    if pattern == "white":
        mask = (hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 100)
    elif pattern == "yellow":
        mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 140)
    elif pattern == "color":
        # RGB Euclidean distance; include antialiasing by adjusting tolerance.
        rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB).astype(np.float32)
        mask = np.linalg.norm(rgb - np.array(color or [255, 255, 255], dtype=np.float32), axis=2) <= tolerance
    else:
        raise ValueError("Неизвестный паттерн OCR.")
    # Keep antialiased edge levels: hard binarization can erase first letters
    # near a colon and punctuation even when confidence is misleadingly high.
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(np.where(mask, gray, 0).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def filter_text(text, pattern):
    if not pattern:
        return text
    match = re.search(pattern, text, flags=re.MULTILINE)
    if match is None:
        return ""
    return match.group("text").strip() if "text" in match.groupdict() else text


def stream_regions(video, crop, interval, start, end, cancel):
    capture = cv2.VideoCapture(video)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not capture.isOpened() or fps <= 0 or count <= 0:
            raise ValueError("Не удалось определить длительность видео.")
        duration = count/fps
    finally:
        capture.release()
    end = duration if end is None else min(end, duration)
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise ValueError("Выберите непустой диапазон внутри видео.")
    x1, y1, x2, y2 = crop
    x, y = round(x1*width), round(y1*height)
    w, h = round(x2*width)-x, round(y2*height)-y
    if min(w, h) <= 0 or min(x, y) < 0 or x+w > width or y+h > height:
        raise ValueError("Некорректная область субтитров.")
    done = threading.Event()
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "4",
            "-ss", str(start), "-i", video, "-t", str(end-start), "-an", "-sn",
            "-vf", f"crop={w}:{h}:{x}:{y}:exact=1,fps={1/interval:.12f}",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"], stdout=subprocess.PIPE, stderr=errors, **HIDDEN)
        def watch_cancel():
            while not done.wait(.1):
                if cancel.is_set():
                    try:
                        process.kill()
                    except OSError:
                        pass
                    return
        watcher = threading.Thread(target=watch_cancel, daemon=True)
        watcher.start()
        try:
            frame_bytes, index = w*h*3, 0
            while True:
                check_cancel(cancel)
                raw = process.stdout.read(frame_bytes)
                if not raw:
                    break
                if len(raw) != frame_bytes:
                    check_cancel(cancel)
                    raise ValueError("Неполный кадр в потоке OCR.")
                time = start+index*interval
                if time >= end:
                    break
                yield time, end, np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                index += 1
            check_cancel(cancel)
            if process.poll() is None and start+index*interval < end:
                process.wait(timeout=10)
            if process.poll() not in (0, None):
                errors.seek(0)
                raise RuntimeError(errors.read().decode("utf-8", errors="replace")[-3000:])
        finally:
            done.set()
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()
            watcher.join(timeout=.2)


def recognize(video, crop, interval, cancel, progress, *, start=0, end=None, pattern="all", color=None,
              tolerance=70, text_pattern="", use_cache=True, reuse_frames=True, cache_path=None, stats=None,
              mode="subtitle", engine_pool=None):
    if not 0.05 <= interval <= 2:
        raise ValueError("Шаг OCR должен быть от 0.05 до 2 секунд.")
    if text_pattern:
        re.compile(text_pattern)
    if mode not in ("subtitle","legacy"):
        raise ValueError('Неизвестный режим OCR.')
    progress(0, "Загрузка локальной модели OCR…")
    engine = None
    try:
        cache = TextCache(cache_path) if use_cache else None
    except (sqlite3.Error,OSError):
        cache = None
    memo = OrderedDict()
    stats = stats if stats is not None else {}
    started = clock.perf_counter()
    stats.update(frames=0, recognized=0, cache_hits=0, reused=0, inference_seconds=0.0)
    model_key = digest(["ocr-strip-v3", mode, revision(OCR_DIR/"det.onnx"), revision(OCR_DIR/"rec.onnx")])
    collector = SubtitleCollector()
    observed_end = start
    def report(position,end):
        elapsed = max(.001,clock.perf_counter()-started)
        completed = min(end-start,max(interval,position-start+interval))
        speed = completed/elapsed
        remaining = max(0,end-start-completed)/max(.001,speed)
        eta = f'{remaining/60:.1f} мин' if remaining >= 60 else f'{remaining:.0f} с'
        progress(min(completed/(end-start),1),f'OCR {position:.1f}/{end:.1f} с · нейросеть {stats["recognized"]} кадров · ×{speed:.2f} · осталось ≈{eta}')
    try:
        for time, observed_end, region in stream_regions(video, crop, interval, start, end, cancel):
            check_cancel(cancel)
            stats["frames"] += 1
            region = filter_image(region, pattern, color, tolerance)
            if region.shape[0] < 100:
                region = cv2.resize(region, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            key = digest([model_key, region.shape, hashlib.sha256(region.tobytes()).hexdigest()])
            cached = memo.get(key) if reuse_frames else None
            if cached is not None:
                stats["reused"] += 1
            elif cache is not None:
                cached = cache.get(key)
                if cached is not None:
                    stats["cache_hits"] += 1
            if cached is not None:
                text, confidence = cached
                collector.add(time, filter_text(text, text_pattern), confidence)
                report(time,observed_end)
                continue
            if engine is None:
                engine = engine_pool.get(mode) if engine_pool else make_engine(mode)
            inference_started = clock.perf_counter()
            result = engine(region, use_cls=False)
            stats['inference_seconds'] += clock.perf_counter()-inference_started
            stats["recognized"] += 1
            rows = []
            if result.txts is not None:
                for box, text, score in zip(result.boxes, result.txts, result.scores):
                    if score >= 0.55:
                        rows.append((float(np.mean(box[:, 1])), float(np.min(box[:, 0])), text, float(score)))
            # Reading order: group boxes on the same baseline before sorting horizontally.
            rows.sort(key=lambda row: row[0])
            lines = []
            for row in rows:
                if not lines or abs(row[0] - lines[-1][0][0]) > 15:
                    lines.append([row])
                else:
                    lines[-1].append(row)
            text = "\n".join(" ".join(row[2] for row in sorted(line, key=lambda row: row[1])) for line in lines)
            confidence = min((row[3] for row in rows), default=0.0)
            if reuse_frames:
                memo[key] = (text, confidence)
                if len(memo) > 256:
                    memo.popitem(last=False)
            if cache is not None:
                cache.put(key, text, confidence)
            collector.add(time, filter_text(text, text_pattern), confidence)
            report(time,observed_end)
        return collector.finish(observed_end)
    finally:
        stats['elapsed_seconds'] = clock.perf_counter()-started
        if cache is not None:
            cache.close()
