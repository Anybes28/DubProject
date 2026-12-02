"""The only module in the basic application that accesses the network."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

from .media import check_cancel

ROOT = Path(__file__).resolve().parents[2]
VOICES = {
    "ru_RU-denis-medium": "Денис",
    "ru_RU-dmitri-medium": "Дмитрий",
    "ru_RU-irina-medium": "Ирина",
    "ru_RU-ruslan-medium": "Руслан",
}
OCR_MODELS = {
    "det.onnx": ("PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx", "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
    "rec.onnx": ("PP-OCRv5/rec/cyrillic_PP-OCRv5_rec_mobile.onnx", "90f761b4bfcce0c8c561c0cb5c887b0971d3ec01c32164bdf7374a35b0982711"),
}


def download(url, path, cancel, progress, checksum=None, algorithm="sha256"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (checksum is None or hashlib.new(algorithm, path.read_bytes()).hexdigest() == checksum):
        return
    temp = path.with_suffix(path.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "DubStudio/0.1"})
        with urllib.request.urlopen(request, timeout=30) as response, temp.open("wb") as output:
            length = int(response.headers.get("Content-Length", 0))
            written = 0
            digest = hashlib.new(algorithm)
            while True:
                check_cancel(cancel)
                block = response.read(1024 * 256)
                if not block:
                    break
                output.write(block)
                digest.update(block)
                written += len(block)
                progress(written / length if length else 0, f"Загрузка {path.name}: {written / 1048576:.1f} МБ")
        if checksum and digest.hexdigest() != checksum:
            raise ValueError(f"Не совпала контрольная сумма {path.name}. Повторите загрузку.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def install_models(cancel, progress, voices=None):
    for name, (route, checksum) in OCR_MODELS.items():
        download(f"https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/{route}",
                 ROOT / "models" / "ocr" / name, cancel, progress, checksum)
    voices = list(VOICES) if voices is None else voices
    metadata_file = ROOT / "models" / "voices.json"
    download("https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json", metadata_file, cancel, progress)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    for voice in voices:
        details = metadata[voice]
        for remote, info in details["files"].items():
            filename = Path(remote).name
            if filename.endswith((".onnx", ".onnx.json")) or filename == "MODEL_CARD":
                target = ROOT / "models" / "voices" / (f"{voice}.MODEL_CARD" if filename == "MODEL_CARD" else filename)
                download(f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{remote}", target,
                         cancel, progress, info.get("md5_digest"), "md5")


if __name__ == "__main__":
    import threading
    install_models(threading.Event(), lambda value, message: print(message, flush=True))
