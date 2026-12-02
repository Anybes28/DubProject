"""Exercise installed local XTTS with separate identity and utterance style."""
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from dubstudio.project import Project
from dubstudio.speech import XttsEngine, pcm


def main():
    root = Path(__file__).resolve().parent.parent
    out = root/'workspace/validation-upgrade'/('xtts-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    profiles = Path(Project().f5_source)/'models/f5-russian/voices'
    profile = json.loads((profiles/'gta6-джейсон.json').read_text(encoding='utf-8'))
    reference = profiles/profile['audio']
    engine = XttsEngine(threading.Event())
    started = time.perf_counter()
    try:
        engine.synthesize('Привет! Мы скоро встретимся.', '', out/'speech.wav',
                          [str(reference)], style=reference)
        audio = pcm(out/'speech.wav')
        assert len(audio) > 4800
        report = dict(seconds=time.perf_counter()-started, duration=len(audio)/48000,
                      device=engine.device, identity_references=1, utterance_style=True)
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('PASS',out,report,flush=True)
    finally:
        engine.close()


if __name__ == '__main__':
    main()
