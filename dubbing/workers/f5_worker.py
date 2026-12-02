"""Read existing Overvoice F5 assets in its own Python environment. Offline only."""
import json
import os
from pathlib import Path
import socket
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import time
import traceback
import wave

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.dont_write_bytecode = True


def deny_network(*args, **kwargs):
    raise RuntimeError("Network is disabled in the local F5 worker.")


def main():
    work, source = map(Path, sys.argv[1:])
    socket.socket.connect = deny_network
    sys.path.insert(0, str(source))
    import numpy as np
    import f5_backend
    from f5_backend import F5Backend
    import f5_text
    from dubstudio.speech_words import question_blocks
    original_blocks=f5_text.speech_blocks
    f5_text.speech_blocks=lambda text,max_bytes=96: question_blocks(
        text,lambda part:original_blocks(part,max_bytes))
    local_profiles = {}
    original_profiles = f5_backend.profiles
    f5_backend.profiles = lambda: {**original_profiles(), **local_profiles}
    backend = F5Backend()
    native_stream=backend.engine.stream
    native_attempt=[0]
    def safe_stream(*args,**kwargs):
        # Native duration is predicted from the reference; retries allocate
        # more mel frames rather than slowing an already truncated waveform.
        kwargs['speed']=min(kwargs.get('speed',.9),(.9,.65,.5)[native_attempt[0]])
        kwargs['seed']=42+native_attempt[0]*137
        return native_stream(*args,**kwargs)
    backend.engine.stream=safe_stream
    try:
        while True:
            if (work / "stop").exists():
                break
            request = work / "request.json"
            if not request.exists():
                time.sleep(.1)
                continue
            try:
                data = json.loads(request.read_text(encoding="utf-8"))
                request.unlink()
                # Disabling reference tempo normalization prevents its cache from
                # writing into the old project. Final fitting happens in Dub Studio.
                voice = data["voice"]
                reference = data.get("reference")
                if isinstance(reference, dict):
                    import hashlib
                    path = Path(reference["audio"])
                    stamp = f"{path.resolve()}:{path.stat().st_mtime_ns}:{reference['text']}"
                    voice = "studio-"+hashlib.sha256(stamp.encode()).hexdigest()[:20]
                    local_profiles[voice] = {"path": path, "text": reference["text"], "speed": 1.0}
                attempt=min(2,max(0,int(data.get('attempt',0))));native_attempt[0]=attempt
                if attempt:
                    from dubstudio.speech_words import sentence_parts
                    parts=sentence_parts(data['text'],80)
                    audio=np.concatenate([piece for index,part in enumerate(parts) for piece in
                        ([np.zeros(round(.1*backend.sample_rate),np.float32)] if index else [])+
                        [backend.synthesize(part,voice,steps=16,normalize_tempo=False)]])
                else:
                    audio = backend.synthesize(data["text"], voice, steps=16, normalize_tempo=False)
                audio=np.pad(audio,(0,round(.2*backend.sample_rate)))
                samples = (np.clip(audio, -1, 1)*32767).astype("<i2")
                with wave.open(data["output"], "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(backend.sample_rate)
                    wav.writeframes(samples.tobytes())
                result = {"ok": True, "device": backend.device}
            except Exception:
                result = {"error": traceback.format_exc()}
            temporary = work / "done.tmp"
            temporary.write_text(json.dumps(result), encoding="utf-8")
            temporary.replace(work / "done.json")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
