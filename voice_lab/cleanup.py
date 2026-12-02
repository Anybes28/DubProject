"""Parent-side cancellable isolation of reference cleanup models."""
import json
from pathlib import Path
import subprocess

from dubstudio.media import HIDDEN,check_cancel
from dubstudio.samples import ROOT

VERSION='mdx-kim2-gtcrn-v1'


def clean_clips(items,work,cancel,progress):
    if not items:return []
    models=ROOT/'models/voice-cleanup';python=ROOT/'.venv-voice-lab/Scripts/python.exe'
    if not python.is_file() or not all((models/name).is_file() for name in ('Kim_Vocal_2.onnx','gtcrn_simple.onnx')):
        raise ValueError('Установите очистку: setup_voice_lab.bat. Без моделей очистка не заменяется простым фильтром.')
    job=work/'cleanup-job.json';result=work/'cleanup-result.json'
    job.write_text(json.dumps(dict(items=items,models=str(models))),encoding='utf-8')
    with (work/'cleanup.log').open('w+b') as log:
        process=subprocess.Popen([str(python),'-X','utf8',str(ROOT/'voice_lab/cleanup_worker.py'),str(job),str(result)],stdout=log,stderr=log,**HIDDEN)
        try:
            while process.poll() is None:
                check_cancel(cancel)
                progress(.2,'Выделение голоса MDX + очистка GTCRN · CPU…')
                cancel.wait(.15)
            if process.returncode:
                log.seek(0);raise RuntimeError(log.read().decode('utf-8',errors='replace')[-3500:])
            check_cancel(cancel)
            return json.loads(result.read_text(encoding='utf-8'))
        finally:
            if process.poll() is None:process.kill()
            process.wait()
