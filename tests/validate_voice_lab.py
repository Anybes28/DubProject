"""Local integration smoke: real bank, both GUIs, custom test prompt, no shared saves."""
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

from PIL import ImageGrab
from dubstudio.app import Studio
from dubstudio.project import Project
from voice_lab.service import collect_bank
from voice_lab.ui import VoiceLab
from tests.test_new_features import tone

ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'workspace/validation-upgrade/voice-lab';out.mkdir(parents=True,exist_ok=True)
    project=Project.load(Path('F:/Recording/GTA6/gta6_6.dub.json'))
    speaker=next(c.speaker for c in project.cues if c.speaker.startswith('Мат'))
    started=time.perf_counter()
    result=collect_bank(project,threading.Event(),lambda *a:None,speakers=[speaker],limit=3,
                        library_root=out/'bank',pitch=1.5,brightness=1)
    report={'elapsed':time.perf_counter()-started,'report':result.report,'samples':result.samples}
    assert result.report['added']>0,report
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    app=Studio();app.withdraw();app.project=project
    lab=VoiceLab(app,standalone=True)
    lab.table.selection_set(speaker)
    lab.update()
    # Ensure primary controls remain visible on the actual display.
    assert lab.prompt.winfo_ismapped()
    assert lab.progress.winfo_y()+lab.progress.winfo_height()<lab.winfo_height()
    ImageGrab.grab(window=lab.winfo_id()).save(out/'laboratory.png')
    calls=[]
    def synth(p,cue,output,*args,**kwargs):
        calls.append((cue.text,cue.speaker,kwargs['engine_name']))
        tone(output);return False
    with patch('voice_lab.ui.synthesize_cached',side_effect=synth),patch('voice_lab.ui.winsound.PlaySound'):
        lab.prompt.delete('1.0','end');lab.prompt.insert('1.0','Проверяем новую фразу!')
        lab.engine.set('f5');lab.test_voice()
        until=time.monotonic()+10
        while app.busy and time.monotonic()<until:app.update();time.sleep(.01)
        assert calls==[('Проверяем новую фразу!',speaker,'f5')],calls
    lab.destroy();app.scratch.cleanup();app.destroy()
    print(json.dumps(report['report'],ensure_ascii=False))


if __name__=='__main__':main()
