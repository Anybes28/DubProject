"""Offline MDX vocal separation + GTCRN denoising; short reference clips only."""
import json
from pathlib import Path
import socket
import sys

import numpy as np


def spectrum(audio, n_fft=7680, hop=1024):
    window=np.hanning(n_fft+1)[:-1].astype(np.float32)
    padded=np.pad(audio,((0,0),(n_fft//2,n_fft//2)),mode='reflect')
    frames=np.lib.stride_tricks.sliding_window_view(padded,n_fft,axis=-1)[:,::hop,:]
    spec=np.fft.rfft(frames*window,axis=-1).transpose(0,2,1)
    return np.stack((spec.real,spec.imag),axis=1).reshape(1,4,n_fft//2+1,-1).astype(np.float32)


def waveform(spec, length, n_fft=7680, hop=1024):
    full=np.zeros((4,n_fft//2+1,spec.shape[-1]),np.float32)
    full[:,:spec.shape[-2]]=spec[0]
    full=full.reshape(2,2,n_fft//2+1,-1)
    frames=np.fft.irfft(full[:,0]+1j*full[:,1],n=n_fft,axis=1).transpose(0,2,1)
    window=np.hanning(n_fft+1)[:-1].astype(np.float32)
    size=hop*(frames.shape[1]-1)+n_fft
    audio=np.zeros((2,size),np.float32);weight=np.zeros(size,np.float32)
    for i,frame in enumerate(frames.transpose(1,0,2)):
        a=i*hop;audio[:,a:a+n_fft]+=frame*window;weight[a:a+n_fft]+=window**2
    audio/=np.maximum(weight,1e-8)
    return audio[:,n_fft//2:n_fft//2+length]


class Cleaner:
    def __init__(self, models):
        import onnxruntime as ort
        import sherpa_onnx as sherpa
        options=ort.SessionOptions();options.intra_op_num_threads=4
        self.mdx=ort.InferenceSession(str(models/'Kim_Vocal_2.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        config=sherpa.OfflineSpeechDenoiserConfig(model=sherpa.OfflineSpeechDenoiserModelConfig(
            gtcrn=sherpa.OfflineSpeechDenoiserGtcrnModelConfig(model=str(models/'gtcrn_simple.onnx')),
            num_threads=2,debug=False,provider='cpu'))
        self.denoiser=sherpa.OfflineSpeechDenoiser(config)

    def __call__(self, source, output):
        import soundfile as sf
        from scipy.signal import resample_poly
        import math
        audio,rate=sf.read(source,dtype='float32',always_2d=True)
        if not 1<=len(audio)/rate<=30.2:raise ValueError('Cleanup accepts 1–30 second clips.')
        original_length=len(audio)/rate
        common=math.gcd(rate,44100)
        audio=resample_poly(audio,44100//common,rate//common,axis=0).T
        if len(audio)==1:audio=np.repeat(audio,2,axis=0)
        audio=audio[:2]
        length=audio.shape[-1];chunk=1024*255;trim=3840;step=chunk-2*trim
        padding=(-length)%step
        padded=np.pad(audio,((0,0),(trim,padding+trim)))
        parts=[]
        for start in range(0,length+padding,step):
            spec=spectrum(padded[:,start:start+chunk])[:,:,:3072]
            prediction=self.mdx.run(None,{self.mdx.get_inputs()[0].name:spec})[0]
            parts.append(waveform(prediction,chunk)[:,trim:-trim])
        vocal=np.concatenate(parts,axis=1)[:,:length].mean(axis=0)
        denoised=self.denoiser(np.ascontiguousarray(vocal,dtype=np.float32),44100)
        result=np.asarray(denoised.samples,dtype=np.float32)
        common=math.gcd(denoised.sample_rate,24000)
        result=resample_poly(result,24000//common,denoised.sample_rate//common)
        target=round(original_length*24000)
        result=np.pad(result,(0,max(0,target-len(result))))[:target]
        peak=float(np.max(np.abs(result)))
        if not np.isfinite(result).all() or peak<1e-5:raise ValueError('Cleanup removed all speech.')
        # No loudness boost: residual background must not be amplified back up.
        result*=min(1,.95/peak)
        sf.write(output,result,24000,subtype='PCM_16')


def main():
    def offline(*args,**kwargs):raise RuntimeError('Cleanup is offline; install models separately.')
    socket.socket.connect=offline
    job=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    cleaner=Cleaner(Path(job['models']))
    result=[]
    for item in job['items']:
        try:
            cleaner(item['path'],item['output'])
            result.append(dict(id=item['id'],path=item['output']))
        except Exception as error:result.append(dict(id=item['id'],error=str(error)))
    target=Path(sys.argv[2]);temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result),encoding='utf-8');temporary.replace(target)


if __name__=='__main__':main()
