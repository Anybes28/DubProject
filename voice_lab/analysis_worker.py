"""Offline CPU ASR + CAMPPlus speaker embeddings for the voice laboratory."""
import json
import os
from pathlib import Path
import socket
import sys
import time

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'


def main():
    def offline(*args,**kwargs):
        raise RuntimeError('Voice analysis is offline; model downloads are disabled.')
    socket.socket.connect=offline
    import numpy as np
    import soundfile as sf
    import onnxruntime as ort
    job=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    mode=sys.argv[3]
    if mode=='embedding':
        import torch
        import torchaudio
        torch.set_num_threads(4)
        options=ort.SessionOptions();options.intra_op_num_threads=4
        session=ort.InferenceSession(job['speaker_model'],sess_options=options,providers=['CPUExecutionProvider'])
    else:
        from faster_whisper import WhisperModel
        model=WhisperModel(job['asr_model'],device='cpu',compute_type='int8',cpu_threads=6,local_files_only=True)
    result=[]
    for item in job['items']:
        try:
            audio,rate=sf.read(item['path'],dtype='float32')
            if audio.ndim>1:audio=audio.mean(axis=1)
            if mode=='embedding':
                wav=torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)
                if rate!=16000:wav=torchaudio.functional.resample(wav,rate,16000)
                feat=torchaudio.compliance.kaldi.fbank(wav,num_mel_bins=80,dither=0,sample_frequency=16000)
                feat=feat-feat.mean(dim=0,keepdim=True)
                embedding=session.run(None,{session.get_inputs()[0].name:feat.unsqueeze(0).numpy()})[0].reshape(-1)
                embedding=embedding/max(float(np.linalg.norm(embedding)),1e-8)
                result.append(dict(id=item['id'],embedding=embedding.tolist()))
            else:
                asr_audio=audio if rate==16000 else np.interp(np.arange(round(len(audio)*16000/rate))*rate/16000,np.arange(len(audio)),audio).astype(np.float32)
                segments,info=model.transcribe(asr_audio,language=job.get('language') or None,
                    beam_size=3,vad_filter=True,condition_on_previous_text=False,temperature=0,
                    vad_parameters={'min_silence_duration_ms':250})
                segments=list(segments)
                text=' '.join(s.text.strip() for s in segments).strip()
                length=len(audio)/rate
                result.append(dict(id=item['id'],text=text,language=info.language,
                    language_probability=float(info.language_probability),
                    avg_logprob=sum(s.avg_logprob for s in segments)/max(1,len(segments)),
                    no_speech_prob=max((s.no_speech_prob for s in segments),default=1),
                    speech_ratio=min(1,sum(s.end-s.start for s in segments)/max(.001,length))))
        except Exception as error:
            result.append(dict(id=item['id'],error=str(error)))
        target=Path(sys.argv[2]);temporary=target.with_suffix('.tmp')
        temporary.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')
        for attempt in range(20):
            try:
                temporary.replace(target)
                break
            except PermissionError:
                if attempt==19:raise
                time.sleep(.025)


if __name__=='__main__':main()
