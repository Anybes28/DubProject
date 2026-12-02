"""Incremental Russian voice autobuilder. Publication is explicit in this CLI only."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import threading
import uuid
import re

from dubstudio.dialogue import apply_cast,key,cast_dialogue
from dubstudio.file_lock import FileLock
from dubstudio.media import check_cancel,audio_tracks
from dubstudio.project import Project
from dubstudio.samples import ROOT,sync_shared_library
from dubstudio.speech import EnginePool
from .service import candidate_segments,collect_bank,russian_reference

PHRASE='Привет! Проверяем голос. Сегодня хороший день для новой поездки. Как твои дела? Осторожно, фургон!'


def read(path,default=None):
    return json.loads(Path(path).read_text(encoding='utf-8-sig')) if Path(path).exists() else copy.deepcopy(default if default is not None else {})


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Registry:
    def __init__(self,root=ROOT):
        self.root=Path(root).resolve();self.data=self.root/'data';self.samples=self.root/'models/samples'
        self.bank=self.data/'voice-library.json';self.profiles=self.data/'voice-profiles.json'
        self.state=self.data/'auto-voice-state.json';self.transaction=self.data/'auto-voice-transaction.json'
        self.lock=self.data/'voice-registry.lock'

    def completed(self):return read(self.state,{'version':1,'completed':{}}).get('completed',{})

    def backup(self,project):
        backup=self.root/'workspace/backups'/('auto-voices-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
        backup.mkdir(parents=True)
        manifest=dict(root=str(self.root),created=datetime.now().astimezone().isoformat(),files=[],missing=[])
        with FileLock(self.lock):
            for path in (self.bank,self.profiles,self.state):
                if path.exists():shutil.copy2(path,backup/path.name)
            project.save(backup/'source-project.dub.json')
            paths={Path(s['path']).resolve() for rows in read(self.bank).values() for s in rows if s.get('path')}
            paths.update(Path(s['path']).resolve() for rows in project.voice_samples.values() for s in rows if s.get('path'))
            paths.update(Path(p).resolve() for p in project.references.values() if p)
            folder=Path(project.f5_source)/'models/f5-russian/voices'
            for voice in project.f5_voices.values():
                profile=folder/f'{voice}.json'
                if not voice or profile.resolve().parent!=folder.resolve():continue
                if profile.is_file():
                    paths.add(profile.resolve());info=read(profile)
                    if info.get('audio'):paths.add((folder/info['audio']).resolve())
            for path in sorted(paths):
                if not path.is_file():manifest['missing'].append(str(path));continue
                target=backup/'files'/(hashlib.sha256(str(path).encode()).hexdigest()[:16]+'-'+path.name)
                target.parent.mkdir(exist_ok=True);shutil.copy2(path,target)
                manifest['files'].append(dict(source=str(path),copy=str(target.relative_to(backup)),sha256=sha(target)))
        atomic(backup/'manifest.json',manifest)
        return backup

    def _publish(self,txn):
        if txn.get('kind')=='restore':
            atomic(self.bank,txn['values']['bank']);atomic(self.profiles,txn['values']['profiles']);atomic(self.state,txn['values']['state'])
            self.transaction.unlink(missing_ok=True)
            return
        row=txn['sample'];path=Path(row['path'])
        if not path.is_file() or sha(path)!=txn['sha256']:
            raise ValueError('Незавершённое обновление: русский WAV отсутствует или повреждён. '+str(self.transaction))
        bank=read(self.bank);profiles=read(self.profiles)
        state=read(self.state,{'version':1,'completed':{}})
        bank[txn['speaker']]=[row]
        profiles[txn['speaker']]=row['variant_profile']
        state.setdefault('completed',{})[txn['key']]=txn['entry']
        atomic(self.bank,bank);atomic(self.profiles,profiles);atomic(self.state,state)
        self.transaction.unlink(missing_ok=True)

    def recover(self):
        with FileLock(self.lock):
            if self.transaction.exists():self._publish(read(self.transaction))

    def commit(self,speaker,sample,backup,source_project,video,track):
        if not sample.get('enabled') or not sample.get('verified') or sample.get('language')!='ru' or not sample.get('speech_checks') or not all(c.get('ok') for c in sample['speech_checks'][-1:]):
            raise ValueError('В автосборку допускается только русский образец с успешной проверкой полного текста.')
        path=Path(sample['path']).resolve()
        if path.parent!=self.samples.resolve():raise ValueError('Готовый WAV должен находиться в models/samples.')
        identity=key(speaker)
        with FileLock(self.lock):
            if identity in self.completed():return False
            old=read(self.bank).get(speaker,[])
            retired=Path(backup)/'retired';retired.mkdir(exist_ok=True)
            atomic(retired/(hashlib.sha256(identity.encode()).hexdigest()[:16]+'.json'),old)
            for row in old:
                previous=Path(row['path']).resolve()
                if previous.is_file():
                    # Preserve the latest bank even if it changed after the initial backup.
                    target=retired/(hashlib.sha256(str(previous).encode()).hexdigest()[:16]+'-'+previous.name)
                    if not target.exists():shutil.copy2(previous,target)
            entry=dict(speaker=speaker,updated=datetime.now().astimezone().isoformat(),sample_id=sample['id'],
                       path=str(path),sha256=sha(path),video=str(video),track=track,
                       project=str(source_project),backup=str(backup),method='clean-en-to-checked-ru-v1')
            txn=dict(speaker=speaker,key=identity,sample=sample,sha256=sha(path),entry=entry)
            atomic(self.transaction,txn);self._publish(txn)
            # Only managed old samples are removed. Original shared Overvoice assets stay intact.
            used={Path(s['path']).resolve() for rows in read(self.bank).values() for s in rows}
            for row in old:
                previous=Path(row['path']).resolve()
                if previous.parent==self.samples.resolve() and previous not in used:
                    try:previous.unlink(missing_ok=True)
                    except OSError:pass  # No longer active; backup already contains a copy.
        return True

    def restore(self,backup):
        backup=Path(backup).resolve();manifest=read(backup/'manifest.json')
        if manifest.get('root')!=str(self.root):raise ValueError('Этот бэкап создан для другой папки программы.')
        source=Project.load(backup/'source-project.dub.json')
        undo=self.backup(source)
        for item in manifest['files']:
            archived=(backup/item['copy']).resolve()
            if not archived.is_relative_to(backup) or not archived.is_file() or sha(archived)!=item['sha256']:
                raise ValueError('Повреждён файл резервной копии: '+str(archived))
            destination=Path(item['source']).resolve()
            if destination.parent==self.samples.resolve():
                destination.parent.mkdir(parents=True,exist_ok=True)
                temporary=destination.with_suffix('.restore.tmp');shutil.copy2(archived,temporary);temporary.replace(destination)
        values=dict(bank=read(backup/'voice-library.json'),profiles=read(backup/'voice-profiles.json'),
                    state=read(backup/'auto-voice-state.json',{'version':1,'completed':{}}))
        with FileLock(self.lock):
            txn=dict(kind='restore',values=values)
            atomic(self.transaction,txn);self._publish(txn)
        return undo


def canonical_project(project):
    project=apply_cast(copy.deepcopy(project))
    aliases={}
    # Prefer the supplied cast over OCR-created lookalikes such as Мaттиa.
    def normalized(name):
        if re.search('[А-Яа-яЁё]',name):name=name.translate(str.maketrans('ABCEHKMOPTXYaceopxy','АВСЕНКМОРТХУасеорху'))
        return key(name)
    for item in read(ROOT/'data/cast.json').get('characters',[]):
        for alias in [item['name'],*item.get('aliases',[])]:aliases.setdefault(normalized(alias),set()).add(item['name'])
    for name in project.voices:
        for alias in [name,*project.aliases.get(name,[])]:
            if normalized(alias) not in aliases:aliases[normalized(alias)]={name}
    for cue in project.cues:
        label=cue.speaker
        prefix=re.match(r'^[A-Za-z0-9 ]{1,12}\s+([А-Яа-яЁё].*)$',label)
        if prefix and normalized(prefix[1]) in aliases:label=prefix[1]
        matches=aliases.get(normalized(label),set())
        if len(matches)==1:cue.speaker=next(iter(matches))
    return project


def plan(project,registry,only=None):
    completed=registry.completed();present={c.speaker for c in project.cues}
    known={n for n,voice in project.voices.items() if voice}|set(project.f5_voices)|set(project.references)|{n for n,rows in project.voice_samples.items() if rows}
    allowed={key(n) for n in only} if only else None
    result=[]
    for speaker in sorted(present):
        if allowed and key(speaker) not in allowed:continue
        status='updated' if key(speaker) in completed else 'eligible' if speaker in known else 'no_voice'
        result.append(dict(speaker=speaker,status=status,candidates=len(candidate_segments(project,[speaker]))))
    return result


def run_project(project,source_project,*,registry=None,cancel=None,progress=print,limit=12,phrase=PHRASE,only=None,
                collector=collect_bank,converter=russian_reference,pool=None):
    registry=registry or Registry();cancel=cancel or threading.Event()
    if not project.video or not Path(project.video).is_file():raise ValueError('Исходное видео проекта не найдено.')
    project=canonical_project(project)
    project.verify_speech=True;project.allow_cross_language_reference=False
    registry.recover()
    report=dict(project=str(source_project),video=project.video,updated=[],skipped=[],failed=[],quality={},backup=None)
    rows=plan(project,registry,only)
    if not any(r['status']=='eligible' and r['candidates']>=2 for r in rows):
        for item in rows:
            if item['status']=='eligible':item['status']='not_enough_fragments'
        report['skipped']=rows
        progress('Новых персонажей с достаточными фрагментами нет; голоса не меняются.')
        return report
    owned=pool is None;pool=pool or EnginePool()
    try:
        backup=registry.backup(project);report['backup']=str(backup)
        progress('Резервная копия: '+str(backup))
        for number,item in enumerate(rows,1):
            check_cancel(cancel);name=item['speaker']
            if item['status']!='eligible' or item['candidates']<2:
                if item['status']=='eligible':item['status']='not_enough_fragments'
                report['skipped'].append(item);continue
            progress(f'[{number}/{len(rows)}] {name}: очистка и русский референс…')
            try:
                with tempfile.TemporaryDirectory(prefix='auto-voice-',dir=backup) as temp:
                    work=Path(temp)
                    # Do not let old synthetic voices bias clustering of the new original voice.
                    draft=copy.deepcopy(project);draft.voice_samples={};draft.sample_selection={};draft.voice_variant_selection={}
                    last_message=['']
                    def stage(fraction,message):
                        if message!=last_message[0]:progress(name+': '+message);last_message[0]=message
                    source=collector(draft,cancel,stage,speakers=[name],limit=limit,cleanup=True,language=project.voice_source_language if project.voice_source_language!='auto' else None,
                                     library_root=work/'source')
                    report['quality'][name]=source.report
                    accepted=[s for s in source.samples.get(name,[]) if s.get('verified') and s.get('enabled')]
                    if not accepted:raise ValueError('Недостаточно чистых согласованных образцов: нужны минимум два и уверенная расшифровка. Голос оставлен прежним.')
                    draft.voice_samples={name:accepted}
                    try:
                        result=converter(draft,name,phrase,cancel,stage,pool=pool,library_root=work/'russian')
                    except ValueError as primary_error:
                        if name not in draft.f5_voices:raise
                        # The target identity still comes from the same original.
                        # Only the Russian pronunciation carrier changes.
                        progress(name+': повтор с русской основой Piper.')
                        report['quality'][name]['primary_conversion_error']=str(primary_error)
                        fallback=copy.deepcopy(draft);fallback.f5_voices.pop(name,None)
                        result=converter(fallback,name,phrase,cancel,stage,pool=pool,library_root=work/'russian')
                    sample=result.samples[name][0]
                    if sample.get('language')!='ru' or not sample.get('speech_checks') or not sample['speech_checks'][-1].get('ok'):
                        raise ValueError('Русская речь не прошла проверку полноты.')
                    original=next(s for s in accepted if s['id']==sample['conversion_parent'])
                    sample.update(enabled=True,verified=True,verification='automatic_russian_autobuild',quality=4,
                                  source=project.video,track=project.audio_track,start=original.get('start'),end=original.get('end'),
                                  variant_profile='auto-ru-'+sample['id'],source_caption=original.get('source_subtitle',''))
                    registry.samples.mkdir(parents=True,exist_ok=True)
                    final=registry.samples/f'{sample["id"]}.wav'
                    if final.exists():raise ValueError('Коллизия имени русского образца.')
                    Path(sample['path']).replace(final);sample['path']=str(final.resolve())
                    try:
                        committed=registry.commit(name,sample,backup,source_project,project.video,project.audio_track)
                    except BaseException:
                        # A written transaction owns the file and will recover next run.
                        done=registry.completed().get(key(name),{})
                        if not registry.transaction.exists() and done.get('sample_id')!=sample['id']:final.unlink(missing_ok=True)
                        raise
                    if committed:
                        report['updated'].append(name);progress(name+': русский голос заменён и отмечен как обновлённый.')
                    else:
                        final.unlink(missing_ok=True);report['skipped'].append(dict(speaker=name,status='updated'))
            except Exception as error:
                if registry.transaction.exists():raise
                from dubstudio.media import Cancelled
                if isinstance(error,Cancelled):raise
                report['failed'].append(dict(speaker=name,error=str(error)))
                progress(name+': пропуск — '+str(error))
            atomic(backup/'run-report.json',report)
        atomic(backup/'run-report.json',report)
        return report
    finally:
        if owned:pool.close()


def new_video(project,path,cancel,progress,start=0,end=None):
    import cv2
    from dubstudio.ocr import recognize
    project=copy.deepcopy(project);project.video=str(Path(path).resolve())
    capture=cv2.VideoCapture(project.video)
    try:
        if not capture.isOpened():raise ValueError('Не удалось открыть видео: '+project.video)
        fps=capture.get(cv2.CAP_PROP_FPS)
        project.duration=capture.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0
    finally:capture.release()
    tracks=audio_tracks(project.video)
    if project.audio_track>=len(tracks):raise ValueError('В новом видео нет выбранной аудиодорожки. Укажите --track (нумерация с 1).')
    project.ocr_start=start;project.ocr_end=end
    progress('OCR нового видео: '+project.video)
    cues=recognize(project.video,project.crop,project.ocr_interval,cancel,lambda f,msg:progress(msg),start=start,end=end,
                   pattern=project.ocr_pattern,color=project.ocr_color,tolerance=project.ocr_tolerance,
                   text_pattern=project.ocr_text_pattern,use_cache=True,mode=project.ocr_mode)
    cues,project,_=cast_dialogue(cues,project);project.cues=cues
    return project


def launch(project):
    """Capture the UI's current unsaved selection; the console owns the long job."""
    import subprocess
    folder=ROOT/'workspace/auto-build-inputs';folder.mkdir(parents=True,exist_ok=True)
    snapshot=folder/(uuid.uuid4().hex+'.dub.json');project.save(snapshot)
    return subprocess.Popen([str(ROOT/'.venv/Scripts/python.exe'),'-X','utf8',
        str(ROOT/'scripts/auto_build_voices.py'),'--project',str(snapshot),'--pause'],cwd=str(ROOT),
        creationflags=getattr(subprocess,'CREATE_NEW_CONSOLE',0))


def main(argv=None):
    parser=argparse.ArgumentParser(description='Бэкап → чистый оригинал → проверенный русский голос → замена. Успешные персонажи пропускаются на следующих видео.')
    parser.add_argument('--project',type=Path,help='Проект .dub.json с репликами / настройками OCR')
    parser.add_argument('--video',type=Path,action='append',help='Другое видео: выполнить OCR с настройками проекта; можно повторять')
    parser.add_argument('--track',type=int,help='Аудиодорожка с голосами, начиная с 1')
    parser.add_argument('--rescan',action='store_true',help='Повторить OCR исходного видео проекта')
    parser.add_argument('--start',type=float,default=0);parser.add_argument('--end',type=float)
    parser.add_argument('--limit',type=int,default=12,help='Максимум исходных фрагментов на персонажа')
    parser.add_argument('--character',action='append',help='Ограничить персонажами (по умолчанию все известные)')
    parser.add_argument('--phrase',default=PHRASE,help='Русская фраза для нового референса')
    parser.add_argument('--dry-run',action='store_true',help='Показать план без OCR, синтеза и замены')
    parser.add_argument('--backup-only',action='store_true',help='Только создать резервную копию текущих голосов')
    parser.add_argument('--restore',type=Path,help='Вернуть библиотеку и инкрементальный журнал из бэкапа автосборки')
    parser.add_argument('--pause',action='store_true',help='Не закрывать консоль после завершения')
    args=parser.parse_args(argv)
    if not 2<=args.limit<=100:parser.error('--limit должен быть от 2 до 100')
    if args.track is not None and args.track<1:parser.error('--track начинается с 1')
    if args.start<0 or args.end is not None and args.end<=args.start:parser.error('Диапазон должен удовлетворять 0 <= start < end')
    if args.restore:
        if args.dry_run or args.backup_only:parser.error('--restore нельзя сочетать с --dry-run / --backup-only')
        registry=Registry()
        with FileLock(registry.data/'auto-voice-build.lock',timeout=.2):
            registry.recover();undo=registry.restore(args.restore)
        print('Библиотека восстановлена. Бэкап состояния до отката: '+str(undo));return 0
    if not args.project:
        import tkinter as tk
        from tkinter import filedialog
        window=tk.Tk();window.withdraw()
        selected=filedialog.askopenfilename(title='Проект для автосборки голосов',filetypes=[('Дубль','*.dub.json')]);window.destroy()
        if not selected:return 0
        args.project=Path(selected)
    project=canonical_project(Project.load(args.project))
    registry=Registry();cancel=threading.Event()
    if args.track is not None:project.audio_track=args.track-1
    if args.dry_run:
        print(json.dumps({'project':str(args.project),'video':project.video,'plan':plan(project,registry,args.character),
                          'new_videos_requiring_ocr':[str(p) for p in args.video or []]},ensure_ascii=False,indent=2));return 0
    with FileLock(registry.data/'auto-voice-build.lock',timeout=.2):
        registry.recover()
        if args.backup_only:print(registry.backup(project),flush=True);return 0
        if not args.video and not args.rescan:
            if not Path(project.video).is_file():raise ValueError('Видео проекта не найдено.')
            if project.audio_track>=len(audio_tracks(project.video)):raise ValueError('Выбранная аудиодорожка отсутствует. Укажите --track.')
        pool=EnginePool();reports=[]
        try:
            videos=args.video or ([Path(project.video)] if args.rescan else [None])
            for video in videos:
                current=new_video(project,video,cancel,lambda m:print(m,flush=True),args.start,args.end) if video else project
                reports.append(run_project(current,args.project,registry=registry,cancel=cancel,pool=pool,
                    progress=lambda m:print(m,flush=True),limit=args.limit,phrase=args.phrase,only=args.character))
                print(json.dumps(reports[-1],ensure_ascii=False,indent=2),flush=True)
        finally:pool.close()
    return 2 if any(r['failed'] for r in reports) else 0


if __name__=='__main__':raise SystemExit(main())
