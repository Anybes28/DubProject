"""Isolated offline CosyVoice 3 worker, shared JSON protocol with XTTS/F5."""
import json
import os
from pathlib import Path
import socket
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import time
import traceback

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['MODELSCOPE_OFFLINE'] = '1'
sys.dont_write_bytecode = True


def main():
    def offline(*args, **kwargs):
        raise RuntimeError('Network is disabled in the local CosyVoice worker.')
    socket.socket.connect = offline
    work, model_dir = map(Path, sys.argv[1:])
    import soundfile as sf
    import torch
    from dubstudio.cosyvoice_runtime import load_model, ReferenceCache, synthesize, convert_voice
    source = Path(__file__).resolve().parents[2]/'vendor/CosyVoice'
    model = load_model(model_dir, source)
    cache = ReferenceCache(model)
    device = 'rocm:'+torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.version.hip else str(model.model.device)
    print('CosyVoice ready:', device, flush=True)
    while not (work/'stop').exists():
        request = work/'request.json'
        if not request.exists():
            time.sleep(.1)
            continue
        try:
            data = json.loads(request.read_text(encoding='utf-8'))
            request.unlink()
            reference = data['reference']
            if isinstance(reference,dict) and reference.get('conversion_source'):
                audio=convert_voice(model,reference['conversion_source'],reference['audio'])
            else:
                import numpy as np
                attempt=min(2,max(0,int(data.get('attempt',0))))
                torch.manual_seed(42+attempt*137)
                from dubstudio.speech_words import sentence_parts
                parts=sentence_parts(data['text'],90 if attempt==2 else 120) if attempt else [data['text']]
                audio=np.concatenate([piece for index,part in enumerate(parts) for piece in
                    ([np.zeros(round(.12*model.sample_rate),np.float32)] if index else [])+
                    [synthesize(model,cache,part,reference,data.get('style'),data.get('delivery','neutral'))]])
                audio=np.pad(audio,(0,round(.2*model.sample_rate)))
            sf.write(data['output'], audio, model.sample_rate, subtype='PCM_16')
            result = {'ok': True, 'device': device}
        except Exception:
            result = {'error': traceback.format_exc()}
        temporary = work/'done.tmp'
        temporary.write_text(json.dumps(result), encoding='utf-8')
        temporary.replace(work/'done.json')


if __name__ == '__main__':
    main()
