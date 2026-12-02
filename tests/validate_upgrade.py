"""Real integration/benchmark of streaming OCR, decoder, proxy and local reference F5."""
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from dubstudio.dialogue import apply_cast, cast_dialogue
from dubstudio.media import create_proxy
from dubstudio.ocr import recognize
from dubstudio.preview import PreviewDecoder, probe_video
from dubstudio.project import Cue, Project
from dubstudio.samples import add_sample, export_dataset
from dubstudio.speech import EnginePool, pcm, synthesize_cached, export_project

ROOT = Path(__file__).resolve().parent.parent


def main():
    out = ROOT/"workspace/validation-upgrade"/datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    video = ROOT/"workspace/validation-game"/"test-two-tracks.mp4"
    cancel = threading.Event()
    report = {}
    def progress(value,message):
        pass
    cache = out/"ocr.sqlite3"
    for label in ("cold", "warm"):
        stats = {}
        started = time.perf_counter()
        cues = recognize(str(video), [.05,.75,.95,.98], .2,cancel,progress,start=1.2,end=6.8,
                         cache_path=cache,stats=stats)
        report["ocr_"+label] = {"seconds":time.perf_counter()-started,**stats}
        if label == "cold":
            expected = cues
        else:
            assert cues == expected
            assert stats["recognized"] == 0
        print(label,report["ocr_"+label],flush=True)
    project = apply_cast(Project())
    cues, project, stats = cast_dialogue(cues,project)
    assert len(cues) == 2, [(cue.speaker,cue.text) for cue in cues]
    metadata = probe_video(str(video))
    assert len(metadata["tracks"]) == 2
    proxy = create_proxy(str(video),out/"proxy.mp4",cancel,progress)
    decoder = PreviewDecoder()
    try:
        started = time.perf_counter()
        for epoch in range(1,51):
            decoder.request(epoch,str(proxy),1+epoch*.02,480,270)
        while time.perf_counter()-started < 15:
            result = decoder.poll()
            if result and result[0] == 50:
                assert result[3] is None,result[3]
                assert result[2].shape[0] <= 270 and result[2].shape[1] <= 480
                report["latest_preview_seconds"] = time.perf_counter()-started
                break
            time.sleep(.01)
        else:
            raise AssertionError("Latest seek request did not reach preview")
    finally:
        decoder.close()
    profile_root = Path(project.f5_source)/"models"/"f5-russian"/"voices"
    reference = json.loads((profile_root/"gta6-джейсон.json").read_text(encoding="utf-8"))
    sample = add_sample("Джейсон",profile_root/reference["audio"],reference["text"],cancel,progress,
                        verified=True,library_root=out/"samples")
    project.voice_samples["Джейсон"] = [sample]
    project.engine = "f5"
    project.duration = 8
    project.video = str(video)
    project.audio_track = 1
    cue = Cue(1,6,"Привет! Мы скоро встретимся.","Джейсон")
    pool = EnginePool()
    try:
        for label in ("cold", "warm"):
            started = time.perf_counter()
            hit = synthesize_cached(project,cue,out/f"speech-{label}.wav",cancel,
                                    pool=pool,cache_dir=out/"speech-cache")
            report["speech_"+label] = {"seconds":time.perf_counter()-started,"hit":hit}
            assert hit == (label == "warm")
        engine = pool.get("f5",project,cancel)
        worker_pid = engine.process.pid
        report["f5_device"] = engine.device
        assert len(pcm(out/"speech-cold.wav")) > 4800
        cue.text = "До встречи. Спасибо!"
        synthesize_cached(project,cue,out/"speech-edited.wav",cancel,pool=pool,cache_dir=out/"speech-cache")
        assert pool.get("f5",project,cancel).process.pid == worker_pid
        project.cues = [cue]
        export_project(project,out/"export",cancel,progress,engine_name="f5",pool=pool,max_speed=2)
        assert len(pcm(out/"export"/"dub.wav")) == 8*48000
        export_dataset(project,"Джейсон",out/"dataset",cancel,progress)
    finally:
        pool.close()
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    print("PASS",out,flush=True)


if __name__ == "__main__":
    main()
