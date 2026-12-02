from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
HIDDEN = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}


class Cancelled(Exception):
    pass


def check_cancel(cancel: threading.Event):
    if cancel.is_set():
        raise Cancelled("Операция отменена.")


def run_ffmpeg(args: list[str], cancel: threading.Event | None = None):
    # communicate(timeout) drains pipes, avoiding a deadlock on long diagnostics.
    process = subprocess.Popen([FFMPEG, "-hide_banner", "-nostdin", "-y", *map(str, args)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, **HIDDEN)
    try:
        while True:
            if cancel is not None:
                check_cancel(cancel)
            try:
                output, error = process.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        process.kill()
        process.communicate()
        raise
    if process.returncode:
        raise RuntimeError(error.decode("utf-8", errors="replace")[-4000:])
    return output


def audio_tracks(path: str) -> list[str]:
    process = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, **HIDDEN)
    info = process.stderr.decode("utf-8", errors="replace")
    tracks = []
    in_audio = False
    for line in info.splitlines():
        if re.search(r"Stream #\d+:\d+", line):
            in_audio = bool(re.search(r"Stream #\d+:\d+.*: Audio:", line))
            if in_audio:
                tracks.append(f"{len(tracks) + 1} · {line.strip()}")
        elif in_audio:
            title = re.match(r"\s*(?:title|handler_name)\s*:\s*(.+)", line)
            if title:
                tracks[-1] += f" · {title.group(1).strip()}"
    return tracks


def extract_reference(video: str, track: int, output: Path, cancel=None, start=None, duration=None, rate=16000, channels=1):
    args = []
    if start is not None:
        args += ["-ss", str(start)]
    args += ["-i", video]
    if duration is not None:
        args += ["-t", str(duration)]
    run_ffmpeg([*args, "-map", f"0:a:{track}", "-vn", "-ac", str(channels), "-ar", str(rate), "-c:a", "pcm_s16le", str(output)], cancel)


def create_proxy(video, output, cancel, progress, *, max_bytes=None, expected_duration=None):
    output = Path(output)
    temporary = output.with_name(output.stem+".part.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    progress(0, "Создаётся лёгкое превью 540p. Исходник для OCR сохраняется…")
    try:
        limit = ['-fs',str(int(max_bytes))] if max_bytes else []
        run_ffmpeg(["-i", str(video), "-map", "0:v:0", "-an", "-sn", "-vf", "scale=-2:540",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-g", "15", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", *limit, str(temporary)], cancel)
        if max_bytes and expected_duration:
            import cv2
            probe = cv2.VideoCapture(str(temporary))
            try:
                actual = probe.get(cv2.CAP_PROP_FRAME_COUNT)/max(.001,probe.get(cv2.CAP_PROP_FPS))
            finally:
                probe.release()
            if actual < expected_duration-1:
                raise ValueError('Полное прокси-превью не помещается в лимит кэша. Увеличьте лимит в «Кэш и место». Исходное видео доступно без прокси.')
        if max_bytes and temporary.stat().st_size > max_bytes:
            raise ValueError('Прокси превысил лимит кэша. Увеличьте лимит в «Кэш и место».')
        check_cancel(cancel)
        temporary.replace(output)
        progress(1, "Лёгкое превью готово.")
        return output
    finally:
        temporary.unlink(missing_ok=True)


def atempo_chain(factor: float) -> str:
    factors = []
    while factor > 2:
        factors.append(2.0)
        factor /= 2
    while factor < 0.5:
        factors.append(0.5)
        factor /= 0.5
    factors.append(factor)
    return ",".join(f"atempo={value:.9f}" for value in factors)
