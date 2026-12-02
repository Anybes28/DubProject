"""Accumulating verified reference clips and exporting a reproducible training set."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
import shutil
import tempfile
import uuid
import wave

import numpy as np

from .cache import digest, revision
from .media import check_cancel, extract_reference, run_ffmpeg
from .file_lock import FileLock

ROOT = Path(__file__).resolve().parents[2]


def audio_metrics(path):
    with wave.open(str(path), "rb") as wav:
        duration = wav.getnframes()/wav.getframerate()
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("Образец должен быть моно PCM16 WAV.")
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)/32768
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Пустой образец.")
    return {"duration": duration, "rms_db": float(20*np.log10(max(1e-6, np.sqrt(np.mean(audio**2))))),
            "clipping": float(np.mean(np.abs(audio) > .99))}


def add_sample(speaker, source, text, cancel, progress, *, track=0, start=0, end=None,
               language="ru", emotion="neutral", verified=False, library_root=None):
    if not text.strip():
        raise ValueError("Введите точную расшифровку образца, а не перевод субтитров.")
    if not verified:
        raise ValueError("Сначала проверьте расшифровку и чистоту записи.")
    if end is not None and not 1 <= end-start <= 30:
        raise ValueError("Выберите от 1 до 30 секунд речи одного персонажа.")
    root = Path(library_root or ROOT / "models" / "samples")
    root.mkdir(parents=True, exist_ok=True)
    identifier = uuid.uuid4().hex
    output = root / f"{identifier}.wav"
    temporary = root / f"{identifier}.part.wav"
    progress(0, "Подготовка голосового образца…")
    try:
        extract_reference(str(source), track, temporary, cancel, start, end-start if end is not None else 30.2, rate=24000)
        metrics = audio_metrics(temporary)
        if not 1 <= metrics["duration"] <= 30.1 or metrics["rms_db"] < -55:
            raise ValueError("Образец слишком короткий, длинный или почти без звука.")
        check_cancel(cancel)
        temporary.replace(output)
        return {"id": identifier, "speaker": speaker, "path": str(output.resolve()), "text": text.strip(),
                "language": language, "emotion": emotion, "enabled": True, "verified": True,
                "quality": 3, "source": str(source), "track": track, "start": start, "end": end, **metrics}
    finally:
        temporary.unlink(missing_ok=True)


def save_library(project, path=None):
    path = Path(path or ROOT / "data" / "voice-library.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve speakers from other projects; updates to an existing speaker are explicit.
    with FileLock(path.parent/'voice-registry.lock'):
        previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        previous.update(project.voice_samples)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(previous, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)


def load_library(project, path=None):
    path = Path(path or ROOT / "data" / "voice-library.json")
    if path.exists():
        for speaker, samples in json.loads(path.read_text(encoding="utf-8")).items():
            project.voice_samples.setdefault(speaker, samples)


def save_voice_profiles(project, speakers, path=None):
    path=Path(path or ROOT/'data/voice-profiles.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(path.parent/'voice-registry.lock'):
        previous=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        previous.update({name:project.voice_variant_selection.get(name,'') for name in speakers})
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(previous,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(path)


def sync_shared_library(project, path=None, profiles_path=None, *, exclude=()):
    """Saved global banks are authoritative; never operate on unsaved lab edits."""
    path=Path(path or ROOT/'data/voice-library.json')
    profiles_path=Path(profiles_path or ROOT/'data/voice-profiles.json')
    changed=set()
    with FileLock(path.parent/'voice-registry.lock',timeout=.1):
        banks=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        profiles=json.loads(profiles_path.read_text(encoding='utf-8')) if profiles_path.exists() else {}
    if banks:
        for speaker,rows in banks.items():
            if speaker in exclude:continue
            if project.voice_samples.get(speaker)!=rows:
                project.voice_samples[speaker]=rows
                changed.add(speaker)
            selected=project.sample_selection.get(speaker,'auto')
            if selected!='auto' and not any(row['id']==selected for row in rows):
                project.sample_selection[speaker]='auto'
    if profiles:
        for speaker,variant in profiles.items():
            if speaker in exclude:continue
            if project.voice_variant_selection.get(speaker,'')!=variant:
                if variant:project.voice_variant_selection[speaker]=variant
                else:project.voice_variant_selection.pop(speaker,None)
                project.sample_selection[speaker]='auto'
                changed.add(speaker)
    return sorted(changed)


def eligible_samples(project, speaker):
    variant=project.voice_variant_selection.get(speaker)
    return [sample for sample in project.voice_samples.get(speaker, [])
            if sample.get("enabled") and sample.get("verified") and Path(sample["path"]).is_file()
            and (not variant or sample.get('variant_profile')==variant)]


def select_reference(project, speaker, text, engine):
    if engine=='piper':return None
    samples = eligible_samples(project, speaker)
    # Russian synthesis must not silently inherit a foreign reference accent.
    russian = bool(re.search('[А-Яа-яЁё]',text))
    strict = russian and not project.allow_cross_language_reference
    if strict:
        samples = [s for s in samples if reference_is_russian(s)]
    selected = project.sample_selection.get(speaker, "auto")
    if selected != "auto":
        samples = [sample for sample in samples if sample["id"] == selected]
        if not samples:
            raise ValueError(f"Выбранный образец персонажа «{speaker}» недоступен или имеет другой язык. Выберите русский образец / автоподбор либо явно разрешите иностранные референсы.")
    emotion = "question" if text.rstrip().endswith("?") else "neutral"
    samples.sort(key=lambda s: (s.get("emotion") == emotion, s.get("quality", 0),
                                -s.get("clipping", 0), -abs(s.get("duration", 0)-6)), reverse=True)
    if samples and engine in ("f5", "cosyvoice"):
        sample = samples[0]
        return {"audio": sample["path"], "text": sample["text"], "id": sample["id"],
                "cross_lingual":russian and not reference_is_russian(sample)}
    if samples and engine == "xtts":
        return [sample["path"] for sample in samples[:3]]
    if engine == "xtts" and project.references.get(speaker):
        if strict:
            raise ValueError(f'«{speaker}»: у WAV-референса неизвестен язык. Добавьте его в библиотеку с проверенной русской расшифровкой или разрешите иностранные референсы.')
        return project.references[speaker]
    if engine in ("cosyvoice", "f5"):
        legacy = project.references.get(speaker) if engine=='cosyvoice' else None
        # Reuse the character's explicitly assigned local Overvoice profile.
        folder = Path(project.f5_source)/"models/f5-russian/voices"
        voice = project.f5_voices.get(speaker, "")
        profile = folder/f"{voice}.json"
        if voice and profile.resolve().parent == folder.resolve() and profile.is_file():
            data = json.loads(profile.read_text(encoding="utf-8"))
            audio = folder/data["audio"]
            if audio.is_file() and (not legacy or Path(legacy).resolve() == audio.resolve()) and (not strict or reference_is_russian(data)):
                return {"audio": str(audio), "text": data["text"], "id": voice}
        if legacy and strict:
            raise ValueError(f'«{speaker}»: язык назначенного WAV не подтверждён как русский. Выберите русский образец в библиотеке или разрешите иностранные референсы.')
        if strict and voice and profile.is_file():
            raise ValueError(f'«{speaker}»: профиль {voice} не содержит подтверждённой русской расшифровки. Назначьте русский референс либо разрешите иностранные.')
        return legacy
    return None


def reference_is_russian(sample):
    language=sample.get('language','').lower().split('-')[0]
    if language:return language=='ru'
    # Compatibility with older banks/profiles without language metadata.
    text=sample.get('text','')
    ru=len(re.findall('[А-Яа-яЁё]',text));latin=len(re.findall('[A-Za-z]',text))
    return ru>=2 and ru>=4*latin


def reference_revision(reference):
    if isinstance(reference, dict):
        return {**reference, "audio": revision(reference.get("audio"))}
    if isinstance(reference, (list, tuple)):
        return [revision(path) for path in reference]
    return revision(reference)


def export_dataset(project, speaker, destination, cancel, progress):
    samples = eligible_samples(project, speaker)
    if not samples:
        raise ValueError("Добавьте хотя бы один проверенный голосовой образец.")
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError("Папка датасета уже существует. Выберите новую папку.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dub-dataset-", dir=destination.parent) as temp:
        ready = Path(temp)/"ready"
        (ready/"wavs").mkdir(parents=True)
        records = []
        for index, sample in enumerate(samples):
            check_cancel(cancel)
            progress(index/len(samples), f"Датасет: {index+1}/{len(samples)}")
            name = f"{index+1:05}.wav"
            target = ready/"wavs"/name
            run_ffmpeg(["-i", sample["path"], "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(target)], cancel)
            records.append({**sample, "audio_path": str(destination/"wavs"/name), **audio_metrics(target)})
        with (ready/"metadata.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output, delimiter="|")
            writer.writerow(["audio_file", "text"])
            writer.writerows((record["audio_path"], record["text"]) for record in records)
        (ready/"manifest.json").write_text(json.dumps({"speaker": speaker, "samples": records,
            "seconds": sum(r["duration"] for r in records), "version": 1}, ensure_ascii=False, indent=2), encoding="utf-8")
        (ready/"README.txt").write_text("Verified reference dataset: 24 kHz mono PCM16. metadata.csv uses audio_file|text.\n"
            "Training requires a separate PyTorch F5 environment, original .pt/.safetensors checkpoint and its exact vocabulary.\n"
            "The Vulkan .tmod file is an inference artifact and is not accepted as a training checkpoint.\n", encoding="utf-8")
        check_cancel(cancel)
        ready.rename(destination)
    progress(1, "Датасет подготовлен.")
    return destination
