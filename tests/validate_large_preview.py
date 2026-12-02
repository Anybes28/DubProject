from datetime import datetime
import json
from pathlib import Path
import time
from unittest.mock import patch

from dubstudio.app import Studio
from dubstudio.media import create_proxy, run_ffmpeg
from dubstudio.preview import probe_video
import threading

ROOT = Path(__file__).resolve().parent.parent


def main():
    out = ROOT/"workspace/validation-upgrade"/("4k-"+datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True)
    video = out/"4k-long-gop.mp4"
    run_ffmpeg(["-f","lavfi","-i","testsrc2=size=3840x2160:rate=30:duration=2",
                "-c:v","libx264","-threads","2","-preset","ultrafast","-crf","24","-g","60",str(video)])
    assert probe_video(str(video))["width"] == 3840
    app = Studio()
    beats = []
    def heartbeat():
        beats.append(time.perf_counter())
        app.after(10,heartbeat)
    heartbeat()
    with patch("dubstudio.app.filedialog.askopenfilename",return_value=str(video)):
        app.open_video()
    deadline = time.perf_counter()+15
    while not hasattr(app,"last_frame") and time.perf_counter() < deadline:
        app.update()
        time.sleep(.005)
    assert hasattr(app,"last_frame"),"4K preview failed"
    for i in range(50):
        app.position.set(.1+i*.025)
        app.seek()
        app.update()
    expected = app.position.get()
    deadline = time.perf_counter()+10
    while time.perf_counter() < deadline:
        app.update()
        if app.displayed_position is not None and abs(app.displayed_position-expected) < .04:
            break
        time.sleep(.005)
    else:
        raise AssertionError("Final 4K scrub request not displayed")
    gaps = [b-a for a,b in zip(beats,beats[1:])]
    report = {"source_size":video.stat().st_size,"dimensions":[3840,2160],
        "preview_shape":list(app.last_frame.shape),"heartbeat_count":len(beats),"max_ui_gap_seconds":max(gaps)}
    assert max(gaps) < 1,report
    app.destroy()
    proxy = create_proxy(str(video),out/"proxy.mp4",threading.Event(),lambda *args:None)
    report["proxy_dimensions"] = [probe_video(str(proxy))["width"],probe_video(str(proxy))["height"]]
    assert report["proxy_dimensions"] == [960,540]
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)


if __name__ == "__main__":
    main()
