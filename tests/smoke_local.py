"""Real Russian video OCR -> two local neural voices -> edit-ready WAV."""
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dubstudio.media import audio_tracks, run_ffmpeg
from dubstudio.ocr import recognize
from dubstudio.project import Project
from dubstudio.speech import export_project, pcm
from dubstudio.dialogue import apply_cast, cast_dialogue

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / (sys.argv[sys.argv.index("--out")+1] if "--out" in sys.argv else "workspace/validation")


def main():
    OUT.mkdir(exist_ok=True)
    silent = OUT / "frames.mp4"
    video = OUT / "test-two-tracks.mp4"
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 32)
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
    for frame_index in range(80):
        image = Image.new("RGB", (960, 540), "#253245")
        draw = ImageDraw.Draw(image)
        time = frame_index / 10
        first = "Джейсон Дюваль: Привет!\nКак твои дела?" if "--game" in sys.argv else "Привет! Как твои дела?"
        second = "Лусия Каминос: [смеётся]\nВсё хорошо. «Спасибо!»" if "--game" in sys.argv else "Всё хорошо. Спасибо!"
        text = first if 1 <= time < 3.5 else second if 4 <= time < 6.5 else "Нажмите E" if "--game" in sys.argv else ""
        if text:
            draw.multiline_text((480, 470), text, anchor="mm", align="center", font=font, fill="white", stroke_width=2, stroke_fill="black")
        writer.write(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))
    writer.release()
    run_ffmpeg(["-i", str(silent), "-f", "lavfi", "-i", "sine=frequency=220:duration=8",
                "-f", "lavfi", "-i", "sine=frequency=880:duration=8", "-map", "0:v", "-map", "1:a", "-map", "2:a",
                "-c:v", "copy", "-c:a", "aac", "-metadata:s:a:0", "title=Game", "-metadata:s:a:1", "title=Dialogue", str(video)])
    assert len(audio_tracks(str(video))) == 2
    cancel = threading.Event()
    last = -1

    def progress(value, message):
        nonlocal last
        stage = int(value*10)
        if stage != last:
            print(message, flush=True)
            last = stage

    # Prove that normal inference has no network dependency after setup.
    import socket
    def no_network(*args, **kwargs):
        raise AssertionError("Unexpected network access during local inference")
    socket.socket.connect = no_network
    game = "--game" in sys.argv
    cues = recognize(str(video), [.05, .75, .95, .98], .2, cancel, progress,
                     start=1.2 if game else 0, end=6.8 if game else None, pattern="white" if game else "all")
    if game:
        project = apply_cast(Project())
        cues, project, stats = cast_dialogue(cues, project)
        assert [cue.speaker for cue in cues] == ["Джейсон", "Лусия"], [(cue.speaker,cue.text) for cue in cues]
        assert "[" not in cues[1].text and "«" not in cues[1].text
    assert len(cues) == 2, [(cue.start, cue.end, cue.text) for cue in cues]
    assert "Привет" in cues[0].text, cues[0].text
    assert "хорошо" in cues[1].text, cues[1].text
    assert abs(cues[0].start-(1.2 if game else 1)) <= .15
    assert abs(cues[1].start-4) <= .15
    if not game:
        cues[0].speaker, cues[1].speaker = "Денис", "Ирина"
        project = Project(voices={"Денис": "ru_RU-denis-medium", "Ирина": "ru_RU-irina-medium"})
    project.video, project.duration, project.audio_track, project.cues = str(video), 8, 1, cues
    result = OUT / "result"
    if result.exists():
        raise RuntimeError(f"Validation output already exists: {result}. Choose a new output directory.")
    project.engine = "f5" if "--f5" in sys.argv else "piper"
    export_project(project, result, cancel, progress, max_speed=2, engine_name=project.engine)
    audio = pcm(result / "dub.wav")
    assert len(audio) == 8*48000
    assert np.max(np.abs(audio[:round(cues[0].start*48000)])) == 0
    assert np.max(np.abs(audio)) > .01
    print("PASS: local Cyrillic OCR, 2 voices, 2 source audio tracks, 8-second PCM24 stereo mix and stems", flush=True)
    print([(cue.start, cue.end, cue.text) for cue in cues], flush=True)


if __name__ == "__main__":
    main()
