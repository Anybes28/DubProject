from pathlib import Path
import json
import time

from PIL import ImageGrab

from dubstudio.app import Studio
from dubstudio.project import Cue
from dubstudio.sample_ui import SampleLibrary

ROOT = Path(__file__).resolve().parent.parent


def main():
    app = Studio()
    video = str(ROOT/"workspace/validation-game"/"test-two-tracks.mp4")
    app.project.video = video
    app.project.duration = 8
    app.project.ocr_start, app.project.ocr_end = 1.2, 6.8
    app.project.cues = [Cue(1.2,3.5,"Привет! Как твои дела?","Джейсон"), Cue(3.9,6.5,"Всё хорошо. Спасибо!","Лусия")]
    app.load_video_ui(["1 · Game", "2 · Dialogue"])
    app.refresh_table(0)
    app.position.set(1.5)
    app.show_frame()
    heartbeats = []
    def heartbeat():
        heartbeats.append(time.perf_counter())
        app.after(10,heartbeat)
    heartbeat()
    deadline = time.perf_counter()+15
    while not hasattr(app,"last_frame") and time.perf_counter() < deadline:
        app.update()
        time.sleep(.005)
    assert hasattr(app,"last_frame"),"Asynchronous preview did not arrive"
    assert len(heartbeats) > 3
    gaps = [b-a for a,b in zip(heartbeats,heartbeats[1:])]
    out = ROOT/"workspace/validation-upgrade"
    app.update()
    ImageGrab.grab(window=app.winfo_id()).save(out/"editor.png")
    library = SampleLibrary(app,"Джейсон")
    library.transcript.insert("1.0","Точная расшифровка образца.")
    library.update()
    ImageGrab.grab(window=library.winfo_id()).save(out/"library.png")
    library.destroy()
    # Zoomed hour-long timeline can select a tiny region accurately.
    app.project.duration = 36000
    app.timeline.configure_duration(36000)
    app.range_start.set(18000)
    app.range_end.set(18010)
    app.timeline.zoom_range()
    app.update()
    assert app.timeline.view_end-app.timeline.view_start <= 12.1
    assert abs(app.timeline.seconds(app.timeline.x(18005))-18005) < .001
    report = {"heartbeat_count":len(heartbeats),"max_ui_gap_seconds":max(gaps),"preview_shape":list(app.last_frame.shape)}
    assert report["max_ui_gap_seconds"] < 1, report
    (out/"ui-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    app.destroy()
    print(report,flush=True)


if __name__ == "__main__":
    main()
