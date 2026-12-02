"""Actual local LM Studio, no mock: proposals, unchanged timing, saved project."""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from dubstudio.dialogue import apply_cast
from dubstudio.llm import LocalClient, apply_proposals, fingerprint, review_subtitles
from dubstudio.project import Cue, Project


def main():
    root = Path(__file__).resolve().parent.parent
    out = root/'workspace/validation-upgrade'/('llm-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    project = apply_cast(Project(duration=12))
    project.llm_model = LocalClient(project.llm_endpoint).models(threading.Event())[0]
    project.cues = [Cue(1,3,'Привeт ! Как твои дeла ?','Джейсон',.8,'Джейсон: Привeт ! Как твои дeла ?'),
        Cue(4,7,'Всё хорoшо. [смеётся] Спасибо !','Лусия',.8),
        Cue(8,11,'Не двигайся!','Джейсон',.99)]
    original = fingerprint(project)
    started = time.perf_counter()
    proposals = review_subtitles(project,[0,1,2],threading.Event(),lambda value,message:print(message,flush=True))
    assert len(proposals) == 3
    assert fingerprint(project) == original
    assert all((item.before.start,item.before.end) == (item.after.start,item.after.end) for item in proposals)
    report = dict(seconds=time.perf_counter()-started,model=project.llm_model,proposals=[asdict(item) for item in proposals])
    project.cues = apply_proposals(project,proposals,original)
    project.save(out/'reviewed.dub.json')
    assert Project.load(out/'reviewed.dub.json').cues == project.cues
    audio_project = apply_cast(Project(duration=8,video=str(root/'workspace/validation-game/test-two-tracks.mp4'),audio_track=1))
    audio_project.llm_model = project.llm_model
    audio_project.cues = [Cue(1.2,3.5,'Привет! Как дела?','Джейсон')]
    audio_proposals = review_subtitles(audio_project,[0],threading.Event(),lambda value,message:print(message,flush=True),
                                      analyze=True,allow_timing=True)
    assert len(audio_proposals) == 1
    report['audio_review'] = [asdict(item) for item in audio_proposals]
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS',out,report['seconds'],flush=True)


if __name__ == '__main__':
    main()
