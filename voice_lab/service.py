"""Collect, identify, transcribe and vary reusable per-character reference audio."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

import numpy as np

from dubstudio.cache import digest,revision
from dubstudio.media import HIDDEN,check_cancel,extract_reference,run_ffmpeg
from dubstudio.samples import ROOT,audio_metrics,save_library,save_voice_profiles,sync_shared_library
from .cleanup import clean_clips,VERSION as CLEANUP_VERSION


def profile_id(pitch,brightness):
    if not math.isfinite(pitch) or not -5<=pitch<=5 or not math.isfinite(brightness) or not -8<=brightness<=8:
        raise ValueError('Тон: от −5 до +5 полутонов; яркость: от −8 до +8 дБ.')
    return digest(['voice-variant-v1',round(pitch,2),round(brightness,2)])[:16]


def candidate_segments(project,speakers=None,*,minimum=2,maximum=12,limit=20):
    if not 1<=minimum<=maximum<=30 or not 1<=limit<=100:
        raise ValueError('Длина образца: 1–30 с; количество на персонажа: 1–100.')
    speakers=set(speakers or (c.speaker for c in project.cues))
    candidates=[]
    cues=sorted(project.cues,key=lambda c:c.start)
    for c in cues:
        if c.speaker not in speakers or c.confidence<.75:
            continue
        if not minimum<=c.end-c.start<=maximum:
            continue
        # Caption overlaps indicate a mixed turn. Don't learn the second person.
        if any(other is not c and other.speaker!=c.speaker and
               min(c.end,other.end)-max(c.start,other.start)>.05 for other in cues):
            continue
        candidates.append(dict(speaker=c.speaker,start=c.start,end=c.end,
                               subtitle=c.text,emotion=c.delivery,confidence=c.confidence))
    by_speaker=defaultdict(list)
    for c in candidates:by_speaker[c['speaker']].append(c)
    result=[]
    for name,rows in by_speaker.items():
        rows.sort(key=lambda c:(c['confidence'],-abs(c['end']-c['start']-6)),reverse=True)
        result.extend(rows[:limit])
    return sorted(result,key=lambda c:(c['speaker'],c['start']))


def similarity_scores(rows,previous=()):
    vectors=np.asarray([r['embedding'] for r in rows],dtype=np.float32)
    if not len(vectors):return []
    vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
    anchors=[r['embedding'] for r in previous if r.get('verified') and r.get('embedding')]
    if anchors:
        center=np.mean(np.asarray(anchors,dtype=np.float32),axis=0)
    else:
        matrix=vectors@vectors.T
        medoid=int(np.argmax(np.median(matrix,axis=1)))
        center=vectors[medoid]
    center/=max(float(np.linalg.norm(center)),1e-8)
    return (vectors@center).tolist()


def transform_voice(source,output,pitch,brightness,cancel):
    profile_id(pitch,brightness)
    ratio=2**(pitch/12)
    filters=f'asetrate={24000*ratio:.6f},aresample=24000,atempo={1/ratio:.8f}'
    if brightness:
        filters+=f',equalizer=f=3000:t=q:w=0.8:g={brightness:.3f}'
    run_ffmpeg(['-i',str(source),'-af',filters,'-ac','1','-ar','24000','-c:a','pcm_s16le',str(output)],cancel)


def analyze_clips(items,work,cancel,progress,*,language=None):
    python=ROOT/'.venv-voice-lab/Scripts/python.exe'
    asr=ROOT/'models/asr/faster-whisper-base'
    speaker_model=ROOT/'models/cosyvoice3/campplus.onnx'
    if not python.is_file() or not (asr/'model.bin').is_file() or not speaker_model.is_file():
        raise ValueError('Модели лаборатории отсутствуют. Запустите setup_voice_lab.bat.')
    job=work/'analysis-job.json';result=work/'analysis-result.json'
    job.write_text(json.dumps(dict(items=items,asr_model=str(asr),speaker_model=str(speaker_model),language=language),ensure_ascii=False),encoding='utf-8')
    merged={item['id']:dict(id=item['id']) for item in items}
    # Separate processes keep the incompatible PyTorch and CTranslate2 OpenMP runtimes isolated.
    for phase,mode in enumerate(('asr','embedding')):
        result=work/f'{mode}-result.json'
        with (work/f'{mode}.log').open('w+b') as log:
            process=subprocess.Popen([str(python),'-X','utf8',str(ROOT/'voice_lab/analysis_worker.py'),str(job),str(result),mode],
                                     stdout=log,stderr=log,**HIDDEN)
            try:
                while process.poll() is None:
                    check_cancel(cancel)
                    try:completed=len(json.loads(result.read_text(encoding='utf-8'))) if result.exists() else 0
                    except (OSError,json.JSONDecodeError):completed=0
                    progress(.25+.275*(phase+completed/max(1,len(items))),f'{mode} - {completed}/{len(items)} - CPU')
                    cancel.wait(.15)
                if process.returncode:
                    log.seek(0)
                    raise RuntimeError(log.read().decode('utf-8',errors='replace')[-3500:])
                for row in json.loads(result.read_text(encoding='utf-8')):merged[row['id']].update(row)
            finally:
                if process.poll() is None:process.kill()
                process.wait()
    return list(merged.values())



@dataclass
class BankResult:
    samples: dict
    report: dict
    profile: str


def collect_bank(project,cancel,progress,*,speakers=None,limit=20,minimum=2,maximum=12,
                 pitch=0,brightness=0,threshold=.65,auto_accept=True,language=None,
                 library_root=None,analyzer=None,cleanup=True,cleaner=None):
    if not project.video or not Path(project.video).is_file():
        raise ValueError('Выберите исходное видео.')
    variant=profile_id(pitch,brightness)
    if not .3<=threshold<=.95:raise ValueError('Порог сходства должен быть от 0,3 до 0,95.')
    rows=candidate_segments(project,speakers,minimum=minimum,maximum=maximum,limit=limit)
    root=Path(library_root or ROOT/'models/samples')
    root.mkdir(exist_ok=True,parents=True)
    existing=[s for bank in project.voice_samples.values() for s in bank]
    known={s.get('source_token') for s in existing}
    hashes={(s.get('original_audio_hash'),s.get('variant_profile')) for s in existing}
    collected=defaultdict(list)
    report=dict(candidates=len(rows),added=0,automatic=0,pending=0,duplicates=0,rejected=[],pitch=pitch,brightness=brightness,
                method='CAMPPlus + локальный Whisper ASR; автоматическая проверка не гарантирует идеальную чистоту записи.')
    committed=[]
    try:
        with tempfile.TemporaryDirectory(prefix='.voice-lab-',dir=root) as temp:
            work=Path(temp);items=[];metadata={}
            for n,row in enumerate(rows):
                check_cancel(cancel)
                token=digest([revision(project.video),project.audio_track,row['start'],row['end'],variant,CLEANUP_VERSION if cleanup else 'raw'])
                if token in known:
                    report['duplicates']+=1;continue
                identifier=uuid.uuid4().hex;path=work/f'{identifier}.wav'
                progress(.25*n/max(1,len(rows)),f'Подготовка образцов · {n+1}/{len(rows)}')
                raw=work/f'{identifier}.mix.wav' if cleanup else path
                extract_reference(project.video,project.audio_track,raw,cancel,row['start'],row['end']-row['start'],rate=44100 if cleanup else 24000,channels=2 if cleanup else 1)
                audio_hash=hashlib.sha256(raw.read_bytes()).hexdigest()
                if (audio_hash,variant) in hashes:
                    report['duplicates']+=1;continue
                items.append(dict(id=identifier,path=str(path)))
                metadata[identifier]=dict(row,source_token=token,audio_hash=audio_hash,raw=str(raw))
                known.add(token);hashes.add((audio_hash,variant))
            if cleanup and items:
                cleaned=(cleaner or clean_clips)([dict(id=i['id'],path=metadata[i['id']]['raw'],output=i['path']) for i in items],work,cancel,progress)
                errors={i['id']:i['error'] for i in cleaned if i.get('error')}
                for identifier,error in errors.items():
                    m=metadata[identifier];report['rejected'].append(dict(speaker=m['speaker'],start=m['start'],reason='Очистка: '+error))
                items=[i for i in items if i['id'] not in errors]
            valid=[]
            for item in items:
                metrics=audio_metrics(item['path']);m=metadata[item['id']]
                if metrics['rms_db']<-45 or metrics['clipping']>.03:
                    report['rejected'].append(dict(speaker=m['speaker'],start=m['start'],reason='Тишина или клиппинг после подготовки.'));continue
                m['metrics']=metrics;valid.append(item)
            items=valid
            results=(analyzer or analyze_clips)(items,work,cancel,progress,language=language) if items else []
            by_speaker=defaultdict(list)
            for r in results:
                if r.get('id') not in metadata:continue
                m=metadata[r['id']]
                if r.get('error') or not r.get('text','').strip() or not r.get('embedding'):
                    report['rejected'].append(dict(speaker=m['speaker'],start=m['start'],reason=r.get('error','ASR не обнаружил речь.')));continue
                by_speaker[m['speaker']].append(r)
            for speaker,analyses in by_speaker.items():
                previous=project.voice_samples.get(speaker,[])
                scores=similarity_scores(analyses,previous)
                support=sum(score>=threshold for score in scores)
                for r,similarity in zip(analyses,scores):
                    check_cancel(cancel)
                    m=metadata[r['id']]
                    if similarity<threshold and len(analyses)>1:
                        report['rejected'].append(dict(speaker=speaker,start=m['start'],reason=f'Другой голос / шум: сходство {similarity:.2f}'));continue
                    anchors=any(s.get('verified') and s.get('embedding') for s in previous)
                    accepted=bool(auto_accept and (support>=2 or anchors) and similarity>=threshold and
                        r['avg_logprob']>=-.65 and r['no_speech_prob']<=.3 and r['speech_ratio']>=.5 and r['language_probability']>=.65)
                    path=root/f'{r["id"]}.wav'
                    variant_path=work/f'{r["id"]}.variant.wav'
                    transform_voice(work/f'{r["id"]}.wav',variant_path,pitch,brightness,cancel)
                    variant_path.replace(path)
                    committed.append(path)
                    metrics=audio_metrics(path)
                    sample=dict(id=r['id'],speaker=speaker,path=str(path.resolve()),text=r['text'].strip(),
                        language=r['language'],emotion=m['emotion'],enabled=accepted,verified=accepted,
                        verification='automatic_asr_embedding' if accepted else 'pending',quality=4 if accepted else 2,
                        cleanup=CLEANUP_VERSION if cleanup else 'none',
                        source=project.video,track=project.audio_track,start=m['start'],end=m['end'],
                        source_subtitle=m['subtitle'],source_token=m['source_token'],original_audio_hash=m['audio_hash'],
                        variant_profile=variant,pitch_semitones=pitch,brightness_db=brightness,
                        speaker_similarity=float(similarity),embedding=r['embedding'],
                        asr_avg_logprob=r['avg_logprob'],asr_language_probability=r['language_probability'],**metrics)
                    collected[speaker].append(sample)
                    report['added']+=1;report['automatic']+=int(accepted);report['pending']+=int(not accepted)
            check_cancel(cancel)
        progress(1,f'База: добавлено {report["added"]} · включено {report["automatic"]} · на проверку {report["pending"]}')
        return BankResult(dict(collected),report,variant)
    except BaseException:
        for path in committed:path.unlink(missing_ok=True)
        raise


def make_variants(project,speaker,pitch,brightness,cancel,progress,*,library_root=None):
    variant=profile_id(pitch,brightness)
    root=Path(library_root or ROOT/'models/samples');root.mkdir(exist_ok=True,parents=True)
    rows=[s for s in project.voice_samples.get(speaker,[]) if Path(s['path']).is_file()]
    seen={s.get('original_audio_hash',s['id']) for s in rows if s.get('variant_profile')==variant}
    rows.sort(key=lambda s:abs(s.get('pitch_semitones',0))+abs(s.get('brightness_db',0)))
    result=[];committed=[]
    try:
        with tempfile.TemporaryDirectory(prefix='.voice-variant-',dir=root) as temp:
            for n,sample in enumerate(rows):
                check_cancel(cancel)
                original=sample.get('original_audio_hash',sample['id'])
                if original in seen:continue
                identifier=uuid.uuid4().hex;temporary=Path(temp)/f'{identifier}.wav';target=root/temporary.name
                progress(n/max(1,len(rows)),f'Вариант голоса · {n+1}/{len(rows)}')
                transform_voice(sample['path'],temporary,pitch-sample.get('pitch_semitones',0),
                                brightness-sample.get('brightness_db',0),cancel)
                temporary.replace(target);committed.append(target)
                result.append({**sample,'id':identifier,'path':str(target.resolve()),'variant_profile':variant,
                               'pitch_semitones':pitch,'brightness_db':brightness,
                               'source_token':digest([original,variant]),**audio_metrics(target)})
                seen.add(original)
        return BankResult({speaker:result},dict(added=len(result),automatic=sum(s.get('verified',False) for s in result),
                          pending=sum(not s.get('verified',False) for s in result),duplicates=0,rejected=[],pitch=pitch,brightness=brightness),variant)
    except BaseException:
        for path in committed:path.unlink(missing_ok=True)
        raise


def apply_bank_result(project,result,*,activate=True,save=True):
    if save:sync_shared_library(project)
    changed=[]
    for speaker,samples in result.samples.items():
        if not samples:continue
        bank=project.voice_samples.setdefault(speaker,[])
        known={s['id'] for s in bank}
        bank.extend(s for s in samples if s['id'] not in known)
        if activate and any(s.get('verified') and s.get('enabled') for s in samples):
            project.voice_variant_selection[speaker]=result.profile
            project.sample_selection[speaker]='auto'
        changed.append(speaker)
    # Write only the banks changed by this job, preserving unrelated projects.
    from types import SimpleNamespace
    if save:
        save_library(SimpleNamespace(voice_samples={name:project.voice_samples[name] for name in changed}))
        if activate:save_voice_profiles(project,changed)
    return changed


def russian_reference(project,speaker,text,cancel,progress,*,pool,library_root=None):
    """Experimental Russian TTS -> CosyVoice VC; never auto-verify or publish."""
    import copy
    from dubstudio.project import Cue
    from dubstudio.speech import synthesize_cached,pcm
    if not re.search('[А-Яа-яЁё]',text) or re.search('[A-Za-z]',text):
        raise ValueError('Для русского референса введите фразу только на русском, без иностранных вставок.')
    rows=[s for s in project.voice_samples.get(speaker,[]) if s.get('verified') and s.get('enabled') and Path(s['path']).is_file()]
    selected=project.sample_selection.get(speaker,'auto')
    if selected!='auto':rows=[s for s in rows if s['id']==selected]
    rows.sort(key=lambda s:(bool(s.get('cleanup') and s['cleanup']!='none'),s.get('quality',0)),reverse=True)
    if not rows:raise ValueError('Сначала соберите, прослушайте и подтвердите чистый образец персонажа в лаборатории.')
    target=rows[0]
    if not target.get('cleanup') or target['cleanup']=='none':
        raise ValueError('Для переноса тембра нужен очищенный образец. Повторите сбор с MDX + GTCRN.')
    root=Path(library_root or ROOT/'models/samples');root.mkdir(parents=True,exist_ok=True)
    identifier=uuid.uuid4().hex;output=root/f'{identifier}.wav'
    base=copy.deepcopy(project)
    base.voice_samples.pop(speaker,None);base.sample_selection.pop(speaker,None)
    base.references.pop(speaker,None);base.voice_variant_selection.pop(speaker,None)
    base.allow_cross_language_reference=False
    base.voices.setdefault(speaker,'ru_RU-irina-medium' if base.genders.get(speaker)=='female' else 'ru_RU-denis-medium')
    engine='f5' if (Path(base.f5_source)/'.venv/Scripts/python.exe').is_file() and base.f5_voices.get(speaker) else 'piper'
    try:
        with tempfile.TemporaryDirectory(prefix='.russian-reference-',dir=root) as temp:
            source=Path(temp)/'russian-source.wav';converted=Path(temp)/'converted.wav'
            progress(.1,f'Русское произношение · исходный {engine}…')
            synthesize_cached(base,Cue(0,30,text,speaker),source,cancel,engine_name=engine,pool=pool)
            verifier=pool.speech_verifier() if project.verify_speech else None
            source_check=verifier.check(source,text,cancel) if verifier else None
            if source_check and not source_check['ok']:
                raise ValueError('Исходная русская речь неполная; перенос отменён. ASR: '+source_check['heard'])
            duration=len(pcm(source))/48000
            if not 2<=duration<=25:raise ValueError('Тестовая русская фраза должна звучать 2–25 секунд. Измените её длину.')
            progress(.5,'Перенос тембра · CosyVoice VC · русский текст сохраняется из исходной речи…')
            conversion_checks=[]
            for attempt in range(2 if verifier else 1):
                # Speech tokenization/causal decoding needs right context at the
                # boundary; padding the INPUT allows the final phoneme to finish.
                padded=Path(temp)/'source-with-tail.wav'
                run_ffmpeg(['-i',str(source),'-af',f'apad=pad_dur={.7+attempt*.5}',
                            '-ac','1','-ar','24000','-c:a','pcm_s16le',str(padded)],cancel)
                pool.get('cosyvoice',project,cancel).convert_voice(padded,target['path'],converted)
                if not verifier:break
                check=verifier.check(converted,text,cancel);conversion_checks.append(check)
                if check['ok']:break
            if conversion_checks and not conversion_checks[-1]['ok']:
                raise ValueError('Перенос тембра пропустил слова; образец не добавлен. ASR: '+conversion_checks[-1]['heard'])
            actual=len(pcm(converted))/48000
            if not .75*duration<=actual<=1.25*duration+1.5:raise ValueError('Перенос сильно изменил длительность. Русский образец не добавлен.')
            run_ffmpeg(['-i',str(converted),'-ac','1','-ar','24000','-c:a','pcm_s16le',str(output)],cancel)
            check_cancel(cancel)
        variant=target.get('variant_profile') or profile_id(0,0)
        sample=dict(id=identifier,speaker=speaker,path=str(output.resolve()),text=text,language='ru',
                    enabled=False,verified=False,quality=3,emotion='neutral',verification='pending_conversion',
                    conversion_parent=target['id'],conversion_method='russian-tts-cosyvoice-vc-v2-checked',
                    russian_source_engine=engine,
                    speech_checks=conversion_checks,
                    cleanup='converted',variant_profile=variant,source=target['path'],**audio_metrics(output))
        report=dict(added=1,automatic=0,pending=1,duplicates=0,rejected=[],pitch=0,brightness=0)
        return BankResult({speaker:[sample]},report,variant)
    except BaseException:
        output.unlink(missing_ok=True);raise
