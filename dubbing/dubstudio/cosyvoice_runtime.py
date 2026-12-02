"""Compatibility adapter for the pinned upstream CosyVoice 3 on Windows/ROCm.

No upstream source files are modified. ONNX token/identity extraction stays on CPU;
PyTorch inference uses the available AMD ROCm device. WAV IO uses soundfile.
"""
from collections import OrderedDict
from pathlib import Path
import sys


def load_model(model_dir, source):
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import torchaudio
    import yaml

    sys.path[:0] = [str(source), str(source/'third_party/Matcha-TTS')]
    torch.set_num_threads(8)
    # RDNA2 has no supported FlashAttention kernel in this installation.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)

    def load_audio(path, *args, **kwargs):
        samples, rate = sf.read(path, dtype='float32', always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(samples.T)), rate
    torchaudio.load = load_audio

    original_session = ort.InferenceSession
    class CpuSession(original_session):
        def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
            super().__init__(path_or_bytes, sess_options=sess_options, providers=['CPUExecutionProvider'], **kwargs)
    ort.InferenceSession = CpuSession

    import cosyvoice.cli.cosyvoice as upstream
    original_yaml = upstream.load_hyperpyyaml
    runtime_keys = {'sample_rate', 'llm_input_size', 'llm_output_size', 'spk_embed_dim',
        'qwen_pretrain_path', 'token_frame_rate', 'token_mel_ratio', 'chunk_size',
        'num_decoding_left_chunks', 'llm', 'flow', 'hift', 'get_tokenizer',
        'allowed_special', 'feat_extractor'}
    def inference_yaml(stream, *args, **kwargs):
        # Training processors/discriminators are not needed for inference and
        # would import Linux-oriented pyworld and allocate extra training models.
        document = yaml.compose(stream)
        document.value = [(key, value) for key, value in document.value
                          if key.value in runtime_keys or key.value.startswith('__set_seed')]
        return original_yaml(yaml.serialize(document), *args, **kwargs)
    upstream.load_hyperpyyaml = inference_yaml
    return upstream.AutoModel(model_dir=str(model_dir), fp16=False, load_trt=False, load_vllm=False)


class ReferenceCache:
    def __init__(self, model, limit=8):
        self.model = model
        self.items = OrderedDict()
        self.limit = limit

    def identity(self, path):
        path = Path(path)
        key = (str(path.resolve()), path.stat().st_mtime_ns)
        if key not in self.items:
            self.items[key] = self.model.frontend._extract_spk_embedding(str(path))
            while len(self.items) > self.limit:
                self.items.popitem(last=False)
        self.items.move_to_end(key)
        return self.items[key]


DELIVERY_INSTRUCTIONS = {
    'neutral': '', 'question': 'Speak with a natural questioning intonation.',
    'happy': '请非常开心地说一句话。', 'sad': '请非常伤心地说一句话。',
    'angry': '请非常生气地说一句话。', 'whisper': 'Please say a sentence in a very soft voice.',
    'shout': 'Please say a sentence as loudly as possible.',
    'slow': '请用尽可能慢地语速说一句话。', 'fast': '请用尽可能快地语速说一句话。'}


def effective_delivery(text, delivery):
    return 'question' if delivery == 'neutral' and '?' in text else delivery


def synthesize(model, cache, text, reference, style=None, delivery='neutral'):
    """Use exact transcript when available; original cue supplies flow conditioning.

    Separate style/identity conditioning is experimental: it does not guarantee
    word-level prosody transfer, particularly between different languages.
    """
    import torch
    text=text.strip()
    delivery=effective_delivery(text,delivery)
    if text and text[-1] not in '.!?…':text+='.'
    path = reference['audio'] if isinstance(reference, dict) else reference
    transcript = reference.get('text', '') if isinstance(reference, dict) else ''
    prefix = 'You are a helpful assistant.<|endofprompt|>'
    if delivery not in DELIVERY_INSTRUCTIONS:
        raise ValueError('Unknown CosyVoice delivery.')
    instruction = DELIVERY_INSTRUCTIONS[delivery]
    instruction_prompt = 'You are a helpful assistant. '+instruction+'<|endofprompt|>'
    with torch.inference_mode():
        if style:
            if instruction:
                inputs = model.frontend.frontend_instruct2(text,instruction_prompt,str(style),model.sample_rate,'')
            else:
                inputs = model.frontend.frontend_cross_lingual(prefix+text, str(style), model.sample_rate, '')
            embedding = cache.identity(path)
            inputs['llm_embedding'] = embedding
            inputs['flow_embedding'] = embedding
            chunks = model.model.tts(**inputs, stream=False)
        elif instruction:
            chunks = model.inference_instruct2(text,instruction_prompt,str(path),stream=False,text_frontend=False)
        elif isinstance(reference,dict) and reference.get('cross_lingual'):
            chunks = model.inference_cross_lingual(prefix+text,str(path),stream=False,text_frontend=False)
        elif transcript:
            chunks = model.inference_zero_shot(text, prefix+transcript, str(path),
                                               stream=False, text_frontend=False)
        else:
            chunks = model.inference_cross_lingual(prefix+text, str(path),
                                                   stream=False, text_frontend=False)
        audio = [chunk['tts_speech'].detach().float().cpu() for chunk in chunks]
        if not audio or sum(item.numel() for item in audio) == 0:
            raise RuntimeError('CosyVoice returned empty speech.')
        result = torch.cat(audio, dim=1).squeeze(0).numpy()
        if not torch.isfinite(torch.from_numpy(result)).all():
            raise RuntimeError('CosyVoice returned non-finite samples.')
        return result


def convert_voice(model, source, reference):
    """Keep source linguistic tokens and use only target flow/identity conditioning."""
    import torch
    with torch.inference_mode():
        chunks=[c['tts_speech'].detach().float().cpu() for c in model.inference_vc(str(source),str(reference),stream=False)]
        if not chunks:raise RuntimeError('CosyVoice VC returned no audio.')
        audio=torch.cat(chunks,dim=1).squeeze(0)
        if not torch.isfinite(audio).all():raise RuntimeError('CosyVoice VC returned invalid audio.')
        return audio.numpy()
