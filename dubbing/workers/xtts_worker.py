"""Optional CPU XTTS worker. No model downloads occur here."""
import json
import os
import socket
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import time
import traceback

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def main():
    def offline(*args, **kwargs):
        raise RuntimeError("Network is disabled in the local XTTS worker.")
    socket.socket.connect = offline
    import torch
    import numpy as np
    import wave
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    work, model_dir = map(Path, sys.argv[1:])
    torch.set_num_threads(10)
    config = XttsConfig()
    config.load_json(str(model_dir / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=str(model_dir), use_deepspeed=False)
    model.cpu().eval()
    identities = {}
    while True:
        if (work / "stop").exists():
            break
        request = work / "request.json"
        if not request.exists():
            time.sleep(0.1)
            continue
        try:
            data = json.loads(request.read_text(encoding="utf-8"))
            request.unlink()
            torch.manual_seed(42+int(data.get('attempt',0))*137)
            reference = data["reference"]
            references = reference if isinstance(reference, list) else [reference]
            identity_key = tuple((path, Path(path).stat().st_mtime_ns) for path in references)
            with torch.inference_mode():
                if identity_key not in identities:
                    identities[identity_key] = model.get_conditioning_latents(audio_path=references)
                style_latent, speaker_embedding = identities[identity_key]
                if data.get("style"):
                    style_latent, _ = model.get_conditioning_latents(audio_path=[data["style"]])
                audio = model.inference(data["text"], "ru", style_latent, speaker_embedding,
                                        enable_text_splitting=True)["wav"]
            samples = (np.clip(audio, -1, 1) * 32767).astype("<i2")
            with wave.open(data["output"], "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(24000)
                wav.writeframes(samples.tobytes())
            result = {"ok": True, "device": "cpu"}
        except Exception:
            result = {"error": traceback.format_exc()}
        temporary = work / "done.tmp"
        temporary.write_text(json.dumps(result), encoding="utf-8")
        temporary.replace(work / "done.json")


if __name__ == "__main__":
    main()
