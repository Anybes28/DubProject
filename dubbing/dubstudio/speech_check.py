"""Local speech completeness checks, isolated from GPU inference and its OpenMP."""
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import subprocess
import tempfile

from .media import HIDDEN,check_cancel

ROOT=Path(__file__).resolve().parents[2]
VERSION='speech-coverage-v1'


from .speech_words import words,coverage,sentence_parts


class SpeechVerifier:
    def __init__(self):
        self.directory=None;self.process=None;self.log=None

    def check(self,path,expected,cancel):
        if self.process is None:
            python=ROOT/'.venv-voice-lab/Scripts/python.exe';model=ROOT/'models/asr/faster-whisper-base'
            if not python.is_file() or not (model/'model.bin').is_file():
                raise ValueError('Для проверки полноты речи нужен локальный Whisper: setup_voice_lab.bat. Проверку можно отключить в настройках голосов.')
            self.directory=tempfile.TemporaryDirectory(prefix='dub-verify-',ignore_cleanup_errors=True)
            work=Path(self.directory.name);self.log=(work/'worker.log').open('w+b')
            self.process=subprocess.Popen([str(python),'-X','utf8',str(ROOT/'dubbing/workers/verify_worker.py'),str(work),str(model)],stdout=self.log,stderr=self.log,**HIDDEN)
        work=Path(self.directory.name);done=work/'done.json';done.unlink(missing_ok=True)
        temp=work/'request.tmp';temp.write_text(json.dumps({'audio':str(Path(path).resolve())}),encoding='utf-8');temp.replace(work/'request.json')
        while not done.exists():
            check_cancel(cancel)
            if self.process.poll() is not None:
                self.log.seek(0);raise RuntimeError(self.log.read().decode('utf-8',errors='replace')[-2500:])
            cancel.wait(.05)
        result=json.loads(done.read_text(encoding='utf-8'))
        if result.get('error'):raise RuntimeError(result['error'])
        return coverage(expected,result['text'])

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                (Path(self.directory.name)/'stop').touch()
                try:self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    subprocess.run(['taskkill','/PID',str(self.process.pid),'/T','/F'],capture_output=True,**HIDDEN)
                    self.process.wait()
            self.process=None
        if self.log:self.log.close();self.log=None
        if self.directory:self.directory.cleanup();self.directory=None
