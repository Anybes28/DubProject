"""Explicit online installation only; runtime analysis never downloads models."""
import json
import os
import hashlib
import urllib.request
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import snapshot_download, hf_hub_download
ROOT=Path(__file__).resolve().parents[1]
revision='ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66'
target=ROOT/'models/asr/faster-whisper-base'
snapshot_download('Systran/faster-whisper-base',revision=revision,local_dir=target,allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.*','preprocessor_config.json'],token=False)
(target/'revision.json').write_text(json.dumps({'repository':'Systran/faster-whisper-base','revision':revision}),encoding='utf-8')
hf_hub_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512','campplus.onnx',revision='29e01c4e8d000f4bcd70751be16fa94bf3d85a18',local_dir=ROOT/'models/cosyvoice3',token=False)
print('Offline voice analysis models installed.')
cleanup=ROOT/'models/voice-cleanup';cleanup.mkdir(parents=True,exist_ok=True)
assets=[
    ('gtcrn_simple.onnx','https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx','e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534'),
    ('Kim_Vocal_2.onnx','https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx','ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b')]
for name,url,expected in assets:
    target=cleanup/name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==expected:continue
    temporary=target.with_suffix('.download')
    urllib.request.urlretrieve(url,temporary)
    if hashlib.sha256(temporary.read_bytes()).hexdigest()!=expected:
        temporary.unlink(missing_ok=True);raise RuntimeError('Model checksum mismatch: '+name)
    temporary.replace(target)
print('Offline MDX / GTCRN cleanup installed.')
