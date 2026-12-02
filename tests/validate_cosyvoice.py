"""Real local CosyVoice: Russian, custom voice, original-cue context, cache and export."""
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from dubstudio.dialogue import apply_cast
from dubstudio.project import Cue, Project
from dubstudio.speech import EnginePool, export_project, pcm, synthesize_cached
from dubstudio.samples import select_reference
from dubstudio.media import run_ffmpeg, audio_tracks


def main():
    root = Path(__file__).resolve().parent.parent
    out = root/'workspace/validation-upgrade'/('cosyvoice-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    project = apply_cast(Project(engine='cosyvoice',allow_cross_language_reference=True))
    cue = Cue(1,8,'Привет! Мы скоро встретимся.','Джейсон')
    project.duration = 9
    project.cues = [cue]
    reference = select_reference(project, cue.speaker, cue.text, 'cosyvoice')
    assert isinstance(reference,dict),reference
    pool, cancel = EnginePool(), threading.Event()
    report = {}
    try:
        started = time.perf_counter()
        hit = synthesize_cached(project,cue,out/'speech.wav',cancel,pool=pool,cache_dir=out/'cache')
        assert not hit
        report['cold_seconds'] = time.perf_counter()-started
        engine = pool.get('cosyvoice',project,cancel)
        report['device'] = engine.device
        report['duration'] = len(pcm(out/'speech.wav'))/48000
        assert report['duration'] > .2
        pid = engine.process.pid
        started = time.perf_counter()
        assert synthesize_cached(project,cue,out/'cached.wav',cancel,pool=pool,cache_dir=out/'cache')
        report['cache_seconds'] = time.perf_counter()-started
        # A known speech reference stands in for a clean selected source cue.
        started = time.perf_counter()
        synthesize_cached(project,cue,out/'styled.wav',cancel,pool=pool,
                          style=reference['audio'],cache_dir=out/'cache')
        assert engine.process.pid == pid
        report['styled_seconds'] = time.perf_counter()-started
        assert len(pcm(out/'styled.wav')) > 4800
        cue.delivery = 'happy'
        assert not synthesize_cached(project,cue,out/'happy.wav',cancel,pool=pool,cache_dir=out/'cache')
        assert not synthesize_cached(project,cue,out/'happy-style.wav',cancel,pool=pool,
                                    style=reference['audio'],cache_dir=out/'cache')
        assert len(pcm(out/'happy-style.wav')) > 4800
        report['delivery_instruction'] = True
        export_project(project,out/'export',cancel,lambda *args:None,
                       engine_name='cosyvoice',pool=pool,max_speed=3,stems=True)
        assert len(pcm(out/'export/dub.wav')) == 9*48000
        source = out/'source-two-tracks.mkv'
        run_ffmpeg(['-f','lavfi','-i','color=c=black:s=320x180:r=10',
            '-f','lavfi','-i','sine=frequency=110:sample_rate=24000',
            '-stream_loop','-1','-i',reference['audio'],'-t','9',
            '-map','0:v','-map','1:a','-map','2:a','-c:v','libx264','-preset','ultrafast',
            '-c:a','pcm_s16le','-metadata:s:a:0','title=Effects',
            '-metadata:s:a:1','title=Dialogue',str(source)],cancel)
        assert len(audio_tracks(str(source))) == 2
        project.video, project.audio_track = str(source), 1
        export_project(project,out/'export-original',cancel,lambda *args:None,
                       engine_name='cosyvoice',pool=pool,max_speed=3,stems=True,follow_reference=True)
        assert len(pcm(out/'export-original/dub.wav')) == 9*48000
        timing = (out/'export-original/timing.csv').read_text(encoding='utf-8-sig')
        assert 'cosyvoice_utterance' in timing
        report['two_track_source_export'] = True
        project.save(out/'project.dub.json')
        assert Project.load(out/'project.dub.json').engine == 'cosyvoice'
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('PASS',out,report,flush=True)
    finally:
        pool.close()


if __name__ == '__main__':
    main()
