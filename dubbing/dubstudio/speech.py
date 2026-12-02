from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import wave
import os
import uuid
import hashlib

import numpy as np

from .media import HIDDEN, atempo_chain, check_cancel, extract_reference, run_ffmpeg
from .project import Project, write_srt
from .dialogue import clean_text
from .cache import CACHE_DIR, digest, revision
from .samples import reference_revision, select_reference
from .storage import prune_cache, settings as cache_settings
import copy

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RATE = 48000


class SilentSpeechError(ValueError):
    """All synthesis attempts lack sustained speech energy."""


class PiperEngine:
    def __init__(self):
        self.loaded = {}

    def synthesize(self, text, voice, output, reference=None, style=None):
        from piper import PiperVoice
        if voice not in self.loaded:
            if not re.fullmatch(r"ru_RU-[a-z]+-medium", voice):
                raise ValueError("Некорректное имя модели Piper.")
            path = ROOT / "models" / "voices" / f"{voice}.onnx"
            if not path.is_file() or not path.with_suffix(".onnx.json").is_file():
                raise ValueError(f"Не установлен голос {voice}. Нажмите «Установить модели».")
            self.loaded[voice] = PiperVoice.load(path, use_cuda=False)
        with wave.open(str(output), "wb") as wav:
            self.loaded[voice].synthesize_wav(text, wav)


class XttsEngine:
    """One isolated worker per export; models stay resident across utterances."""

    def __init__(self, cancel):
        self.cancel = cancel
        self.process = None
        self.log = None
        self.directory = None

    requires_reference = True

    def worker_config(self):
        python = ROOT / ".venv-xtts" / "Scripts" / "python.exe"
        model = ROOT / "models" / "xtts"
        if not python.is_file() or not (model / "model.pth").is_file():
            raise ValueError("XTTS не установлен. См. README: отдельная установка XTTS.")
        return python, ROOT / "dubbing/workers/xtts_worker.py", model

    def synthesize(self, text, voice, output, reference=None, style=None, delivery="neutral", attempt=0):
        ref_paths = reference if isinstance(reference, list) else [reference]
        if self.requires_reference and (not reference or not all(path and Path(path).is_file() for path in ref_paths)):
            raise ValueError("XTTS нужен WAV-референс персонажа (6–15 секунд чистой речи).")
        if self.process is None:
            python, worker, model = self.worker_config()
            self.directory = tempfile.TemporaryDirectory(prefix="dub-worker-", ignore_cleanup_errors=True)
            self.log = (Path(self.directory.name) / "worker.log").open("w+b")
            self.process = subprocess.Popen([str(python), "-X", "utf8", str(worker), self.directory.name, str(model)],
                                            stdout=self.log, stderr=self.log, **HIDDEN)
        work = Path(self.directory.name)
        request = work / "request.json"
        temporary = work / "request.tmp"
        (work / "done.json").unlink(missing_ok=True)
        temporary.write_text(json.dumps({"text": text, "voice": voice, "reference": reference, "style": str(style) if style else None,
                                         "output": str(output), "delivery": delivery,"attempt":attempt}, ensure_ascii=False, default=str), encoding="utf-8")
        temporary.replace(request)
        while not (work / "done.json").exists():
            check_cancel(self.cancel)
            if self.process.poll() is not None:
                self.log.seek(0)
                raise RuntimeError(self.log.read().decode("utf-8", errors="replace")[-4000:])
            self.cancel.wait(0.1)
        result = json.loads((work / "done.json").read_text(encoding="utf-8"))
        self.device = result.get("device", "cpu")
        if "error" in result:
            raise RuntimeError(result["error"])

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                (Path(self.directory.name) / "stop").touch()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    # venv's Windows launcher may own a Python child. Stop the
                    # entire worker tree, never just the launcher holding its PID.
                    if HIDDEN:
                        subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True, **HIDDEN)
                    else:
                        self.process.kill()
                    self.process.wait()
        if self.log:
            self.log.close()
        if self.directory:
            self.directory.cleanup()


class F5Engine(XttsEngine):
    requires_reference = False

    def __init__(self, cancel, source):
        super().__init__(cancel)
        self.source = Path(source)

    def worker_config(self):
        python = self.source / ".venv" / "Scripts" / "python.exe"
        model = self.source / "models" / "f5-russian" / "f5-russian-v2-f16.tmod"
        if not python.is_file() or not model.is_file():
            raise ValueError("Не найден существующий F5/Vulkan. Укажите папку Overvoice в настройках движка.")
        return python, ROOT / "dubbing/workers/f5_worker.py", self.source


class CosyVoiceEngine(XttsEngine):
    requires_reference = False

    def convert_voice(self,source,reference,output):
        super().synthesize('', 'conversion', output,
                           reference={'audio':str(reference),'conversion_source':str(source)})

    def worker_config(self):
        python = ROOT/".venv-cosyvoice/Scripts/python.exe"
        model = ROOT/"models/cosyvoice3"
        required = ("cosyvoice3.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v3.onnx",
                    "CosyVoice-BlankEN/model.safetensors", "CosyVoice-BlankEN/tokenizer_config.json")
        if not python.is_file() or not (ROOT/"vendor/CosyVoice/cosyvoice/cli/cosyvoice.py").is_file() or not all((model/name).is_file() for name in required):
            raise ValueError("CosyVoice 3 не установлен полностью. Запустите setup_cosyvoice.bat.")
        return python, ROOT/"dubbing/workers/cosyvoice_worker.py", model

    def synthesize(self, text, voice, output, reference=None, style=None, delivery="neutral", attempt=0):
        audio = reference.get("audio") if isinstance(reference, dict) else reference
        if not audio or not Path(audio).is_file():
            raise ValueError("CosyVoice: добавьте образец персонажа в библиотеку, назначьте WAV или профиль Overvoice.")
        super().synthesize(text, voice, output, reference, style, delivery=delivery,attempt=attempt)


def create_engine(name, project, cancel):
    if name == "cosyvoice":
        return CosyVoiceEngine(cancel)
    if name == "f5":
        return F5Engine(cancel, project.f5_source)
    if name == "xtts":
        return XttsEngine(cancel)
    return PiperEngine()


def engine_voice(project, speaker, engine_name):
    if engine_name == "f5":
        voice = project.f5_voices.get(speaker)
        if not voice:
            raise ValueError(f"Не назначен профиль F5 персонажу «{speaker}».")
        return voice
    return project.voices[speaker]


class EnginePool:
    """The UI runs serial jobs; keep loaded models alive between previews/exports."""
    def __init__(self):
        self.engines = {}
        self.verifier = None

    def speech_verifier(self):
        if self.verifier is not None and self.verifier.process is not None and self.verifier.process.poll() is not None:
            self.verifier.close();self.verifier=None
        if self.verifier is None:
            from .speech_check import SpeechVerifier
            self.verifier=SpeechVerifier()
        return self.verifier

    def get(self, name, project, cancel):
        key = (name, project.f5_source if name == "f5" else "")
        engine = self.engines.get(key)
        if engine is not None and getattr(engine, "process", None) is not None and engine.process.poll() is not None:
            engine.close()
            del self.engines[key]
            engine = None
        if engine is None:
            engine = create_engine(name, project, cancel)
            self.engines[key] = engine
        if hasattr(engine, "cancel"):
            engine.cancel = cancel
        return engine

    def close(self):
        if self.verifier is not None:self.verifier.close();self.verifier=None
        for engine in self.engines.values():
            if hasattr(engine, "close"):
                engine.close()
        self.engines.clear()


def synthesis_key(project, speaker, text, engine_name, reference, style):
    voice = engine_voice(project, speaker, engine_name)
    if engine_name == "piper":
        model = [revision(ROOT/"models"/"voices"/f"{voice}.onnx"), revision(ROOT/"models"/"voices"/f"{voice}.onnx.json")]
    elif engine_name == "f5":
        folder = Path(project.f5_source)/"models"/"f5-russian"
        profile = folder/"voices"/f"{voice}.json"
        audio = None
        if profile.is_file():
            audio = folder/"voices"/json.loads(profile.read_text(encoding="utf-8"))["audio"]
        model = [revision(folder/"f5-russian-v2-f16.tmod"), revision(profile), revision(audio),
                 revision(Path(project.f5_source)/"f5_backend.py"), revision(ROOT/"dubbing/workers/f5_worker.py")]
    elif engine_name == "cosyvoice":
        folder = ROOT/"models/cosyvoice3"
        model = [revision(folder/file) for file in ("llm.pt", "flow.pt", "hift.pt", "cosyvoice3.yaml", "speech_tokenizer_v3.onnx", "campplus.onnx")]
        model += [revision(ROOT/"dubbing/workers/cosyvoice_worker.py"), revision(ROOT/"dubbing/dubstudio/cosyvoice_runtime.py")]
    else:
        model = [revision(ROOT/"models"/"xtts"/"model.pth"), revision(ROOT/"dubbing/workers/xtts_worker.py")]
    style_key = hashlib.sha256(Path(style).read_bytes()).hexdigest() if style and Path(style).is_file() else None
    return digest(["speech-v5-questions", project.verify_speech, engine_name, voice, text, model, reference_revision(reference), style_key])


def synthesize_cached(project, cue, output, cancel, *, engine_name=None, engine=None, pool=None, force=False,
                      style=None, cache_dir=None, allow_unverified=False, verification=None):
    if verification is not None:verification.clear()
    check_cancel(cancel)
    name = engine_name or project.engine
    text = clean_text(cue.text)
    if not project.allow_cross_language_reference and re.search('[А-Яа-яЁё]',text):
        style = None  # The unverified source mix may carry foreign pronunciation and noise.
    if not text:
        raise ValueError("После удаления ремарок текст пуст.")
    reference = select_reference(project, cue.speaker, text, name)
    # Test/external engines have an independent lifecycle and are not cached implicitly.
    cacheable = engine is None or isinstance(engine, (PiperEngine, XttsEngine)) or hasattr(engine, "cache_identity")
    key = synthesis_key(project, cue.speaker, text, name, reference, style)
    if name == "cosyvoice":
        key = digest([key,cue.delivery])
    if hasattr(engine, "cache_identity"):
        key = digest([key, engine.cache_identity])
    cache = Path(cache_dir or CACHE_DIR/"speech")/f"{key}.wav"
    if cacheable and cache.is_file() and not force:
        try:
            with wave.open(str(cache), "rb") as wav:
                valid = wav.getnframes() > 0
            if valid:valid=audible_file(cache,cancel)
            audit={}
            if cache.with_suffix('.check.json').is_file():
                audit=json.loads(cache.with_suffix('.check.json').read_text(encoding='utf-8'))
                attempts=audit.get('attempts',[])
                if attempts and not attempts[-1].get('ok'):valid=False
            if valid:
                shutil.copyfile(cache, output)
                if verification is not None:verification.update(audit)
                cache.touch()
                return True
        except (wave.Error, EOFError, OSError, ValueError):
            pass
    check_cancel(cancel)
    owned = engine is None and pool is None
    engine = engine or (pool.get(name, project, cancel) if pool else create_engine(name, project, cancel))
    verifier=None;owned_verifier=False
    best_path=Path(output).with_suffix(f'.{uuid.uuid4().hex}.best.wav')
    best=None
    try:
        options = {"style": style}
        if name == "cosyvoice":
            options["delivery"] = cue.delivery
        checks=[]
        if project.verify_speech and isinstance(engine,XttsEngine):
            if pool:verifier=pool.speech_verifier()
            else:
                from .speech_check import SpeechVerifier
                verifier=SpeechVerifier();owned_verifier=True
        attempts=3 if isinstance(engine,XttsEngine) else 1
        for attempt in range(attempts):
            check_cancel(cancel)
            if isinstance(engine,XttsEngine):options['attempt']=attempt
            engine.synthesize(text, engine_voice(project, cue.speaker, name), output, reference, **options)
            audible=audible_file(output,cancel)
            result=(verifier.check(output,text,cancel) if verifier and audible else
                    dict(ok=audible,coverage=0,missing=[],heard=''))
            result['audible']=audible
            if not audible:
                result.update(ok=False,missing=[text],reason='silent_audio')
            checks.append(result)
            if result['ok']:break
            if allow_unverified:
                if audible:
                    rank=(result.get('coverage',0),-len(result.get('missing',[])))
                    if best is None or rank>best[0]:
                        shutil.copyfile(output,best_path);best=(rank,attempt)
        if not checks[-1]['ok']:
            last=checks[-1]
            if allow_unverified and best is not None:
                shutil.copyfile(best_path,output)
                chosen=checks[best[1]]
                if verification is not None:
                    verification.update(expected=text,attempts=checks,selected_attempt=best[1],
                        warning=f'ASR не подтвердил: {", ".join(chosen["missing"])}. Распознано: {chosen["heard"]}. Проверьте на слух.')
                # Keep the best audible take for this export, never in the
                # verified speech cache or a voice-training reference bank.
                return False
            Path(output).unlink(missing_ok=True)
            if not any(row.get('audible') for row in checks):
                if verification is not None:verification.update(expected=text,attempts=checks)
                raise SilentSpeechError(f'«{cue.speaker}»: после {attempts} попыток нет слышимой речи.')
            raise ValueError(f'«{cue.speaker}»: после трёх попыток не подтверждён полный текст. Не распознано: {", ".join(last["missing"])}. ASR: {last["heard"]}. Проверьте текст или смените референс; неполная речь не сохранена в кэш.')
        if verification is not None and checks:
            verification.update(expected=text,attempts=checks)
            if checks[-1].get('warning'):verification['warning']=checks[-1]['warning']
        check_cancel(cancel)
        if cacheable:
            with wave.open(str(output), "rb") as wav:
                if wav.getnframes() <= 0:
                    raise ValueError("Движок вернул пустой WAV.")
            if cache_dir is None and Path(output).stat().st_size > cache_settings()['limit_mb']*1048576:
                return False
            cache.parent.mkdir(parents=True, exist_ok=True)
            temp = cache.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                shutil.copyfile(output, temp)
                temp.replace(cache)
                if checks:
                    audit=cache.with_suffix('.check.json');audit_temp=cache.with_suffix(f'.{uuid.uuid4().hex}.check.tmp')
                    audit_temp.write_text(json.dumps({'expected':text,'attempts':checks},ensure_ascii=False),encoding='utf-8');audit_temp.replace(audit)
                if cache_dir is None:
                    prune_cache(protected=[project.proxy_video],throttle=True)
            finally:
                temp.unlink(missing_ok=True)
        return False
    finally:
        best_path.unlink(missing_ok=True)
        if owned_verifier:verifier.close()
        if owned and hasattr(engine, "close"):
            engine.close()


def pcm(path, rate=SAMPLE_RATE, cancel=None):
    raw = run_ffmpeg(["-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "f32le", "pipe:1"], cancel)
    return np.frombuffer(raw, dtype="<f4").copy()


def audible_file(path,cancel):
    check_cancel(cancel)
    try:
        with wave.open(str(path),'rb') as wav:
            if wav.getsampwidth()!=2:raise wave.Error('Decode with FFmpeg')
            rate=wav.getframerate()
            audio=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32768
            audio=audio.reshape(-1,wav.getnchannels()).mean(axis=1)
    except (wave.Error,EOFError):
        audio=pcm(path,cancel=cancel);rate=SAMPLE_RATE
    return audible_vocalization(audio,rate,max_seconds=None)


def audible_vocalization(audio,rate,max_seconds=6):
    if not len(audio) or not np.isfinite(audio).all() or (max_seconds is not None and len(audio)/rate>max_seconds):
        return False
    # Require sustained audible energy rather than a click or padded silence.
    window=max(1,round(.02*rate))
    padded=np.pad(audio,(0,(-len(audio))%window))
    rms=np.sqrt(np.mean(padded.reshape(-1,window)**2,axis=1))
    return int(np.count_nonzero(rms>.0002))*.02>=.06


def activity_bounds(audio, rate):
    """Conservative energy gate; analysis, not a neural diarizer or emotion model."""
    if len(audio) == 0:
        return 0.0, 0.0, -120.0
    window = max(1, round(0.02 * rate))
    padded = np.pad(audio, (0, (-len(audio)) % window))
    energy = np.sqrt(np.mean(padded.reshape(-1, window) ** 2, axis=1))
    threshold = max(0.004, float(np.max(energy)) * 0.10)
    active = np.flatnonzero(energy > threshold)
    if not len(active):
        return 0.0, len(audio) / rate, -120.0
    start = max(0, active[0] * window / rate - 0.04)
    end = min(len(audio) / rate, (active[-1] + 1) * window / rate + 0.08)
    rms_db = 20 * math.log10(max(float(np.sqrt(np.mean(audio ** 2))), 1e-6))
    return start, end, rms_db


def speech_window(project, cue, *, end_limit=None):
    """Independent absolute windows: borrowing pauses never moves later starts."""
    next_start = min((c.start for c in project.cues if c.start>cue.start+1e-6),default=None)
    end = cue.end
    if project.natural_timing:
        end = cue.end+project.timing_extra
        if next_start is not None:
            end = min(end,max(cue.end,next_start-.04))
        if project.duration>cue.end:
            end = min(end,project.duration)
        if end_limit is not None:
            end = min(end,end_limit)
        end = max(cue.end,end)
    return end-cue.start,next_start


def compact_long_pauses(audio, rate, target):
    """Reduce only long near-silence, and only when needed to fit the slot."""
    remove = max(0,len(audio)-round(target*rate))
    if not remove:
        return audio,0.0
    window = max(1,round(.01*rate))
    count = len(audio)//window
    if not count:
        return audio,0.0
    energy = np.sqrt(np.mean(audio[:count*window].reshape(count,window)**2,axis=1))
    quiet = energy < .00001
    boundaries = np.diff(np.r_[False,quiet,False].astype(np.int8))
    cuts = []
    for lo,hi in zip(np.flatnonzero(boundaries==1),np.flatnonzero(boundaries==-1)):
        if lo==0 or hi==count or (hi-lo)*window<round(.35*rate):
            continue
        amount = min(remove,(hi-lo)*window-round(.18*rate))
        if amount<=0:
            continue
        middle = (lo+hi)*window//2
        cuts.append((middle-amount//2,middle-amount//2+amount))
        remove -= amount
        if not remove:
            break
    if not cuts:
        return audio,0.0
    chunks,cursor = [],0
    for lo,hi in cuts:
        chunks.append(audio[cursor:lo])
        cursor=hi
    chunks.append(audio[cursor:])
    result=np.concatenate(chunks)
    return result,(len(audio)-len(result))/rate


def fit_clip(source, output, slot, max_speed, cancel, *, natural=False, stats=None):
    if not math.isfinite(slot) or slot<=0:
        raise ValueError('Длительность окна речи должна быть положительной.')
    audio = pcm(source, cancel=cancel)
    _, _, rms_db = activity_bounds(audio, SAMPLE_RATE)
    # Keep quiet final syllables and consonants. RMS bounds are analysis only.
    active=np.flatnonzero(np.abs(audio)>1e-6)
    start=max(0,(int(active[0])/SAMPLE_RATE)-.04) if len(active) else 0.0
    end=min(len(audio)/SAMPLE_RATE,(int(active[-1])+1)/SAMPLE_RATE+.14) if len(active) else len(audio)/SAMPLE_RATE
    if not audible_vocalization(audio,SAMPLE_RATE,max_seconds=None):
        raise SilentSpeechError("Движок вернул пустой звук или тишину.")
    stats = stats if stats is not None else {}
    stats['raw_active_seconds'] = end-start
    fitting_source = source
    if natural:
        trimmed = audio[round(start*SAMPLE_RATE):round(end*SAMPLE_RATE)]
        compacted,saved = compact_long_pauses(trimmed,SAMPLE_RATE,slot*min(max_speed,1.35))
        stats['silence_removed_seconds'] = saved
        if saved:
            # The synthesis cache retains the raw voice, untouched by fitting.
            fitting_source = Path(output).with_suffix('.pauses.wav')
            with wave.open(str(fitting_source),'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE)
                wav.writeframes((np.clip(compacted,-1,1)*32767).astype('<i2').tobytes())
            start,end = 0.0,len(compacted)/SAMPLE_RATE
    duration = max(0.001, end - start)
    factor = max(1.0, duration / slot)
    if natural and factor>min(max_speed,1.35):
        # A soft fit may overlap another voice, but never cuts words or moves
        # the next cue. Such spill is explicitly recorded in timing.csv.
        slot = duration/min(max_speed,1.35)*1.03+.01
        factor = max(1.0,duration/slot)
        stats['soft_overflow'] = True
    stats['fit_capacity_seconds'] = slot
    if factor > max_speed + 0.001:
        raise ValueError(f"Нужно ускорение ×{factor:.2f} (лимит ×{max_speed:.2f}). Сократите текст или расширьте таймкод.")
    # Trim only outer silence; atempo preserves pitch. Never silently cut speech.
    filters = f"atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS,{atempo_chain(factor)}"
    run_ffmpeg(["-i", str(fitting_source), "-af", filters, "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-c:a", "pcm_f32le", str(output)], cancel)
    fitted = pcm(output, cancel=cancel)
    capacity = round(slot * SAMPLE_RATE)
    # FFmpeg atempo can differ slightly from its nominal duration; correct, don't truncate.
    for _ in range(3):
        if len(fitted) <= capacity:
            break
        correction = len(fitted) / capacity * 1.01
        factor *= correction
        if factor > max_speed + 0.001:
            raise ValueError("После подгонки превышен лимит темпа. Увеличьте таймкод или лимит.")
        run_ffmpeg(["-i", str(fitting_source), "-af", f"atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS,{atempo_chain(factor)}",
                    "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_f32le", str(output)], cancel)
        fitted = pcm(output, cancel=cancel)
    if len(fitted) > capacity:
        raise ValueError("Не удалось уместить реплику без обрезания речи.")
    # A short fade removes boundary clicks without altering the timing.
    fade = min(round(SAMPLE_RATE * 0.004), len(fitted) // 2)
    if fade:
        fitted[:fade] *= np.linspace(0, 1, fade)
        fitted[-fade:] *= np.linspace(1, 0, fade)
    return fitted, factor


def fit_with_reference(raw, output, duration, max_speed, cancel, source=None, *, natural=False, stats=None):
    """Use identical source timing/loudness for preview and final export."""
    offset, slot, target_db = 0.0, duration, None
    if source is not None:
        segment = pcm(source, rate=16000, cancel=cancel)
        begin, finish, rms_db = activity_bounds(segment, 16000)
        if rms_db > -50 and finish-begin >= .2:
            offset,target_db = begin,rms_db
            slot = max(.001,duration-begin) if natural else min(duration-begin,finish-begin)
    fitted, factor = fit_clip(raw, output, slot, max_speed, cancel,natural=natural,stats=stats)
    gain = 1.0
    if target_db is not None:
        _, _, generated_db = activity_bounds(fitted, SAMPLE_RATE)
        gain = 10**(max(-6, min(6, target_db-generated_db))/20)
    return fitted, factor, offset, gain


def mixed_blocks(clips, total_samples, cancel, block_size=SAMPLE_RATE*10):
    pending = sorted((offset, path, gain, Path(path).stat().st_size//4) for offset, path, gain in clips)
    cursor, active = 0, []
    for start in range(0, total_samples, block_size):
        check_cancel(cancel)
        end = min(start+block_size, total_samples)
        while cursor < len(pending) and pending[cursor][0] < end:
            active.append(pending[cursor])
            cursor += 1
        active = [clip for clip in active if clip[0]+clip[3] > start]
        block = np.zeros(end-start, dtype="<f4")
        for offset, path, gain, length in active:
            lo, hi = max(start, offset), min(end, offset+length)
            if hi <= lo:
                continue
            view = np.memmap(path, dtype="<f4", mode="r", offset=(lo-offset)*4, shape=(hi-lo,))
            try:
                block[lo-start:hi-start] += view*gain
            finally:
                del view
        yield block


def write_mix(clips, total_samples, raw_path, wav_path, cancel, fixed_gain=None):
    # Only a ten-second block is resident. No full-length raw timeline per stem.
    peak = 0.0
    if fixed_gain is None:
        for block in mixed_blocks(clips, total_samples, cancel):
            peak = max(peak, float(np.max(np.abs(block))))
        scale = min(1.0, .97/max(peak, .00001))
    else:
        scale = fixed_gain
    with tempfile.TemporaryFile() as errors:
        from .media import FFMPEG
        process = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
            "-ac", "2", "-c:a", "pcm_s24le", "-rf64", "auto", str(wav_path)],
            stdin=subprocess.PIPE, stderr=errors, stdout=subprocess.DEVNULL, **HIDDEN)
        try:
            for block in mixed_blocks(clips, total_samples, cancel):
                process.stdin.write((block*scale).astype("<f4", copy=False).tobytes())
            process.stdin.close()
            while process.poll() is None:
                check_cancel(cancel)
                cancel.wait(.05)
            if process.returncode:
                errors.seek(0)
                raise RuntimeError(errors.read().decode("utf-8", errors="replace")[-3000:])
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
        finally:
            if not process.stdin.closed:
                process.stdin.close()
    return scale


def export_project(project: Project, destination: Path, cancel, progress, *, max_speed=1.6,
                   stems=True, follow_reference=False, engine_name="piper", references=None, engine=None, pool=None,
                   selection=None):
    project.validate()
    if not project.cues:
        raise ValueError("Нет реплик для озвучки.")
    render_start, render_end = 0.0, max(project.duration, max(cue.end for cue in project.cues))
    export_cues = project.cues
    if selection is not None:
        render_start, render_end = selection
        if not (math.isfinite(render_start) and math.isfinite(render_end) and 0 <= render_start < render_end):
            raise ValueError("Некорректный диапазон экспорта.")
        export_cues = [cue for cue in project.cues if cue.start < render_end and cue.end > render_start]
        if not export_cues:
            raise ValueError("В выбранном диапазоне нет реплик.")
        if any(cue.start < render_start-.001 or cue.end > render_end+.001 for cue in export_cues):
            raise ValueError("Реплика пересекает границу тестового экспорта. Расширьте диапазон до всей реплики.")
    if not 1 <= max_speed <= 4:
        raise ValueError("Лимит ускорения: от 1 до 4.")
    for cue in project.cues:
        if cue.speaker not in project.voices:
            raise ValueError(f"Не назначен голос персонажу «{cue.speaker}».")
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Папка экспорта уже существует. Выберите новое имя.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if references is not None:
        project = copy.deepcopy(project)
        project.references = references
    if engine_name == "xtts":
        for speaker in {cue.speaker for cue in project.cues}:
            ref = select_reference(project, speaker, "", "xtts")
            paths = ref if isinstance(ref, list) else [ref]
            if not ref or not all(path and Path(path).is_file() for path in paths):
                raise ValueError(f"Для XTTS назначьте WAV-референс персонажу «{speaker}».")
    local_pool = pool or (EnginePool() if engine is None else None)
    try:
        # Transactional export: a failed/cancelled job never leaves a 'finished' mix.
        with tempfile.TemporaryDirectory(prefix=".dub-export-", dir=destination.parent) as temp:
            work = Path(temp)
            ready = work / "result"
            ready.mkdir()
            clips, report, speech_reviews, missing_cues = [], [], [], []
            for index, cue in enumerate(sorted(export_cues, key=lambda x: x.start)):
                check_cancel(cancel)
                progress(index/len(export_cues)*.85, f"Озвучка {index+1}/{len(export_cues)} · {cue.speaker}")
                raw = work/"speech.wav"
                style, source = None, None
                if follow_reference:
                    if not project.video:
                        raise ValueError("Для анализа исходной дорожки выберите видео.")
                    # Decode only this utterance, never a multi-hour source track.
                    source = work/"cue-reference.wav"
                    extract_reference(project.video, project.audio_track, source, cancel, cue.start, cue.end-cue.start)
                    if engine_name in ("xtts", "cosyvoice"):
                        style = source
                verification={}
                slot,next_start = speech_window(project,cue,end_limit=render_end if selection is not None else None)
                fitting_stats = {}
                hit=False
                try:
                    hit = synthesize_cached(project, cue, raw, cancel, engine_name=engine_name,
                                            engine=engine, pool=local_pool, style=style,
                                            allow_unverified=True,verification=verification)
                    fitted, factor, offset_seconds, gain = fit_with_reference(
                        raw, work/"fit.wav", slot, max_speed, cancel, source,
                        natural=project.natural_timing,stats=fitting_stats)
                except SilentSpeechError as error:
                    # Preserve the timeline and all other voices. A missing cue
                    # is explicitly reported; never label this a complete dub.
                    missing_cues.append(cue)
                    verification.update(expected=clean_text(cue.text),omitted=True,
                                        warning=f'НЕТ ОЗВУЧКИ: {error}')
                    fitted=np.zeros(0,dtype=np.float32)
                    factor,offset_seconds,gain=1.0,0.0,1.0
                except ValueError as error:
                    raise ValueError(f"Реплика {index+1}: {error}\n{cue.text}") from error
                speech_warning=verification.get('warning','')
                if speech_warning:
                    speech_reviews.append(dict(cue=index+1,speaker=cue.speaker,start=cue.start,end=cue.end,**verification))
                clip = work/f"clip-{index}.f32"
                fitted.astype("<f4").tofile(clip)
                offset = max(0, round((cue.start+offset_seconds-render_start)*SAMPLE_RATE))
                absolute_end = cue.start+offset_seconds+len(fitted)/SAMPLE_RATE
                if selection is not None and absolute_end>render_end+.001:
                    raise ValueError(f'Реплика {index+1} в мягком режиме заканчивается на {absolute_end:.3f} с. Расширьте конец тестового диапазона, чтобы не обрезать речь.\n{cue.text}')
                clips.append((cue.speaker, offset, clip, gain))
                overlap = max(0,absolute_end-next_start) if next_start is not None else 0
                report.append({"cue": index+1, "speaker": cue.speaker, "start": cue.start, "end": cue.end,
                    "audio_start": offset/SAMPLE_RATE, "audio_end": (offset+len(fitted))/SAMPLE_RATE,
                    "speed": round(factor,3), "review": "; ".join((["ускорение"] if factor > 1.3 else [])+
                        ([speech_warning] if speech_warning else [])+
                        (["проверьте OCR / персонажа"] if cue.confidence < .85 else [])+
                        (["наложение следующей реплики"] if overlap>.01 else [])),
                    "timing_mode":"natural" if project.natural_timing else "strict",
                    "available_end":cue.start+slot,"overlap_next_seconds":round(overlap,3),
                    "speech_spill_seconds":round(max(0,absolute_end-cue.end),3),
                    "silence_removed_seconds":round(fitting_stats.get('silence_removed_seconds',0),3),
                    "ocr_confidence": cue.confidence, "text": clean_text(cue.text), "source_text": cue.source_text,
                    "delivery": cue.delivery, "delivery_note": cue.delivery_note, "llm_note": cue.llm_note,
                    "synthesis_cache": hit, "source_track": project.audio_track if source else None,
                    "style_conditioning": f"{engine_name}_utterance" if style else "voice_reference_only"})
            if selection is None:
                render_end = max(render_end,render_start+max(row['audio_end'] for row in report))
            total = round((render_end-render_start)*SAMPLE_RATE)
            progress(0.88, "Сборка WAV 48 кГц / 24 бит…")
            mix_gain = write_mix([(o, p, g) for _, o, p, g in clips], total, work / "mix.f32", ready / "dub.wav", cancel)
            stem_map = {}
            if stems:
                for index, speaker in enumerate(dict.fromkeys(cue.speaker for cue in export_cues), 1):
                    check_cancel(cancel)
                    filename = f"voice-{index:02}.wav"
                    stem_map[filename] = speaker
                    write_mix([(o, p, g) for s, o, p, g in clips if s == speaker], total, work / "stem.f32", ready / filename, cancel, fixed_gain=mix_gain)
            write_srt(export_cues, ready / "subtitles.ru.srt")
            if missing_cues:write_srt(missing_cues,ready/'missing-speech.srt')
            (ready/'speech-review.json').write_text(json.dumps(speech_reviews,ensure_ascii=False,indent=2),encoding='utf-8')
            project.save(ready / "project.dub.json")
            with (ready / "timing.csv").open("w", encoding="utf-8-sig", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(report[0]), delimiter=";")
                writer.writeheader()
                writer.writerows(report)
            (ready / "export.json").write_text(json.dumps({"sample_rate": SAMPLE_RATE, "bits": 24, "channels": 2,
                "duration": total/SAMPLE_RATE, "timeline_start": render_start, "audio_track": project.audio_track, "engine": engine_name,
                "follow_reference": follow_reference, "mix_gain": mix_gain, "stems": stem_map,
                "speech_review_count":len(speech_reviews),"missing_speech_count":len(missing_cues),
                "complete":not missing_cues}, ensure_ascii=False, indent=2), encoding="utf-8")
            check_cancel(cancel)
            ready.rename(destination)
            label=f'Экспорт с пропусками ({len(missing_cues)})' if missing_cues else 'Готово'
            progress(1, f"{label}: {destination}"+(f' · Проверьте на слух {len(speech_reviews)} реплик: speech-review.json' if speech_reviews else ''))
        return destination
    finally:
        if pool is None:
            if local_pool is not None:
                local_pool.close()
            elif hasattr(engine, "close"):
                engine.close()
