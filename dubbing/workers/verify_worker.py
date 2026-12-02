"""Resident offline Russian ASR; no PyTorch imports in this process."""
import json
import os
from pathlib import Path
import socket
import sys
import time

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'


def main():
    def offline(*args,**kwargs):raise RuntimeError('Speech verification is offline.')
    socket.socket.connect=offline
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from faster_whisper import WhisperModel
    import math
    work,model_dir=map(Path,sys.argv[1:])
    model=WhisperModel(str(model_dir),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    while not (work/'stop').exists():
        request=work/'request.json'
        if not request.exists():time.sleep(.03);continue
        try:
            data=json.loads(request.read_text(encoding='utf-8'));request.unlink()
            audio,rate=sf.read(data['audio'],dtype='float32',always_2d=True);audio=audio.mean(axis=1)
            divisor=math.gcd(rate,16000);audio=resample_poly(audio,16000//divisor,rate//divisor)
            audio=np.pad(audio,(1600,4800))
            segments,_=model.transcribe(audio,language='ru',beam_size=5,temperature=0,
                vad_filter=False,condition_on_previous_text=False)
            result={'text':' '.join(s.text.strip() for s in segments).strip()}
        except Exception as error:result={'error':str(error)}
        temp=work/'done.tmp';temp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');temp.replace(work/'done.json')


if __name__=='__main__':main()
