"""Bounded frame decoding in a separate process; Tk never opens a video decoder."""
from __future__ import annotations

from collections import OrderedDict
import multiprocessing as mp
from pathlib import Path
import queue

import cv2


def probe_video(path):
    from .media import audio_tracks
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise ValueError("Не удалось прочитать видео.")
        return {"duration": capture.get(cv2.CAP_PROP_FRAME_COUNT)/fps, "fps": fps,
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), "tracks": audio_tracks(str(path))}
    finally:
        capture.release()


def replace_pending(mailbox, value):
    try:
        mailbox.put_nowait(value)
        return
    except queue.Full:
        pass
    try:
        mailbox.get_nowait()
    except queue.Empty:
        pass
    try:
        mailbox.put_nowait(value)
    except queue.Full:
        # A concurrent reader owns the old message. The next UI tick retries.
        pass


def decode_worker(requests, results):
    cv2.setNumThreads(2)
    capture, source, fps = None, None, 25.0
    frames, used = OrderedDict(), 0
    try:
        while True:
            request = requests.get()
            if request is None:
                break
            while True:
                try:
                    newer = requests.get_nowait()
                    if newer is None:
                        return
                    request = newer
                except queue.Empty:
                    break
            epoch, path, seconds, width, height = request
            try:
                if path != source:
                    if capture is not None:
                        capture.release()
                    capture = cv2.VideoCapture(path)
                    if not capture.isOpened():
                        raise ValueError("Не удалось открыть предпросмотр.")
                    source, fps = path, capture.get(cv2.CAP_PROP_FPS) or 25.0
                    frames.clear()
                    used = 0
                target = max(0, round(seconds*fps))
                key = (target, width, height)
                if key in frames:
                    frame = frames.pop(key)
                    frames[key] = frame
                else:
                    position = round(capture.get(cv2.CAP_PROP_POS_FRAMES))
                    # Near-forward playback is sequential; far seeks use the index.
                    if target < position or target-position > max(2, fps*.6):
                        capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                    else:
                        for _ in range(max(0, target-position)):
                            capture.grab()
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError("Кадр недоступен. Попробуйте чуть более раннюю позицию.")
                    h, w = frame.shape[:2]
                    scale = min(1.0, width/w, height/h)
                    if scale < 1:
                        frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
                    frames[key] = frame
                    used += frame.nbytes
                    while used > 32*1024*1024 and len(frames) > 1:
                        _, evicted = frames.popitem(last=False)
                        used -= evicted.nbytes
                replace_pending(results, (epoch, target/fps, frame, None))
            except Exception as error:
                replace_pending(results, (epoch, seconds, None, str(error)))
    finally:
        if capture is not None:
            capture.release()


class PreviewDecoder:
    def __init__(self):
        context = mp.get_context("spawn")
        self.requests = context.Queue(maxsize=1)
        self.results = context.Queue(maxsize=2)
        self.process = context.Process(target=decode_worker, args=(self.requests, self.results), daemon=True)
        self.process.start()
        self.pending = None

    def request(self, epoch, path, seconds, width=640, height=360):
        self.pending = (epoch, str(path), float(seconds), max(1, width), max(1, height))
        self.pump()

    def pump(self):
        if self.pending is not None:
            try:
                self.requests.put_nowait(self.pending)
                self.pending = None
            except queue.Full:
                pass

    def poll(self):
        self.pump()
        latest = None
        while True:
            try:
                latest = self.results.get_nowait()
            except queue.Empty:
                return latest

    def close(self):
        replace_pending(self.requests, None)
        self.process.join(timeout=.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1)
        for channel in (self.requests, self.results):
            channel.cancel_join_thread()
            channel.close()
