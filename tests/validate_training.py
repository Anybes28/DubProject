"""Real optimizer/checkpoint smoke with a tiny model and synthetic tone, not voice quality."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import wave


def main():
    import numpy as np
    import torch
    from ema_pytorch import EMA
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer

    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent.parent
    out = root/'workspace/validation-upgrade'/('training-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    vocab_path = out/'vocab.txt'
    vocab_path.write_text(' \nа\nб\n',encoding='utf-8')
    vocab,size = get_tokenizer(str(vocab_path),'custom')
    config = dict(dim=64,depth=2,heads=2,ff_mult=2,text_dim=32,conv_layers=1,
                  text_mask_padding=False,pe_attn_head=1)
    mel = dict(target_sample_rate=24000,n_mel_channels=100,hop_length=256,
               win_length=1024,n_fft=1024,mel_spec_type='vocos')
    model = CFM(transformer=DiT(**config,text_num_embeds=size,mel_dim=100),
                vocab_char_map=vocab,mel_spec_kwargs=mel)
    initial = out/'tiny.pt'
    torch.save({'ema_model_state_dict':EMA(model,include_online_model=False).state_dict()},initial)
    audio = out/'tone.wav'
    signal = np.sin(np.arange(48000)*2*np.pi*220/24000)*.1
    with wave.open(str(audio),'wb') as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000)
        wav.writeframes((signal*32767).astype('<i2').tobytes())
    dataset = out/'dataset'
    dataset.mkdir()
    (dataset/'manifest.json').write_text(json.dumps(dict(speaker='smoke',samples=[
        dict(audio_path=str(audio),text='аба',duration=2)])),encoding='utf-8')
    job = dict(checkpoint=str(initial),vocab=str(vocab_path),dataset=str(dataset),
               output=str(out/'run'),architecture='F5TTS_Base',epochs=2,
               learning_rate=.00001,device='cpu',model_config=config)
    Path(job['output']).mkdir()
    request = out/'job.json'
    request.write_text(json.dumps(job),encoding='utf-8')
    with (out/'training.log').open('w',encoding='utf-8') as log:
        result = subprocess.run([sys.executable,'-X','utf8',str(root/'dubbing/training/train_f5.py'),str(request)],
                                stdout=log,stderr=log)
    if result.returncode:
        raise RuntimeError((out/'training.log').read_text(encoding='utf-8')[-6000:])
    checkpoint = torch.load(out/'run/checkpoints/model_last.pt',map_location='cpu',weights_only=True)
    assert checkpoint['update'] == 2,checkpoint.keys()
    assert any(not torch.equal(value,checkpoint['model_state_dict'][key])
               for key,value in model.state_dict().items() if key in checkpoint['model_state_dict'])
    print('PASS real optimizer, two updates, changed weights:',out,flush=True)


if __name__ == '__main__':
    main()
