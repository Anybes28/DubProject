"""Standalone or embedded voice laboratory with shared saved reference banks."""
import copy
import json
from pathlib import Path
import re
import tkinter as tk
from tkinter import filedialog,messagebox,ttk
import winsound

from dubstudio.dialogue import assign_from_pool
from dubstudio.media import audio_tracks,extract_reference
from dubstudio.project import Project,read_srt,Cue
from dubstudio.sample_ui import SampleLibrary
from dubstudio.samples import load_library,sync_shared_library,save_voice_profiles,save_library,reference_is_russian
from dubstudio.speech import synthesize_cached
from .service import apply_bank_result,collect_bank,make_variants,russian_reference


class DraftHost:
    """Use the shared task runner and Tk root, but keep unsaved banks private."""
    def __init__(self,lab):self.lab=lab
    def __getattr__(self,name):
        if name=='project':return self.lab.project
        if name=='track':return self.lab.track
        return getattr(self.lab.app,name)
    def __str__(self):return str(self.lab.app)


class VoiceLab(tk.Toplevel):
    def __init__(self,app,standalone=False):
        super().__init__(app)
        self.app,self.standalone=app,standalone
        self.project=copy.deepcopy(app.project)
        self.project_path=app.project_path
        self.project_dirty=False
        self.pending=set()
        self.title('Лаборатория голосов · сбор базы, варианты и тесты')
        self.geometry('1120x900');self.minsize(1000,820)
        self.configure(bg='#10151f')
        if not standalone:self.transient(app)
        self.protocol('WM_DELETE_WINDOW',self.close)
        body=ttk.Frame(self,padding=16);body.pack(fill='both',expand=True)
        ttk.Label(body,text='Персонажи → чистые образцы → свой вариант голоса',font=('Segoe UI',15,'bold')).pack(anchor='w')
        ttk.Label(body,text='Результаты анализа — черновик. Дубляж получит изменения только после «Сохранить голоса».\nДля английского оригинала: очистка → подтверждение образца → «Создать русский референс» → прослушивание.',wraplength=1050).pack(anchor='w',pady=8)
        row=ttk.Frame(body);row.pack(fill='x',pady=5)
        self.add_button(row,'Открыть проект…',self.open_project)
        self.add_button(row,'Импорт SRT…',self.open_srt)
        self.add_button(row,'Выбрать видео…',self.choose_video)
        self.add_button(row,'Сохранить проект…',self.save_project)
        self.add_button(row,'Сохранить голоса',self.save_voices)
        self.file_info=ttk.Label(body,text='',wraplength=1060);self.file_info.pack(anchor='w')
        row=ttk.Frame(body);row.pack(fill='x',pady=8)
        ttk.Label(row,text='Дорожка с голосами:').pack(side='left')
        self.track=ttk.Combobox(row,state='readonly',width=80);self.track.pack(side='left',fill='x',expand=True,padx=8)
        self.track.bind('<<ComboboxSelected>>',lambda e:self.set_track())
        self.language=tk.StringVar(value=self.project.voice_source_language)
        ttk.Combobox(row,state='readonly',textvariable=self.language,values=['auto','en','ru','it','es'],width=7).pack(side='right')
        table_frame=ttk.Frame(body);table_frame.pack(fill='both',expand=True,pady=8)
        self.table=ttk.Treeview(table_frame,columns=('name','cues','samples','active','change'),show='headings',selectmode='browse',height=6)
        for col,title,width in [('name','Персонаж',230),('cues','Реплик',70),('samples','Образцов',90),('active','Включено',90),('change','Последний анализ / изменения',460)]:
            self.table.heading(col,text='Русских' if col=='active' else title);self.table.column(col,width=width,stretch=col in ('name','change'))
        self.table.pack(side='left',fill='both',expand=True)
        scrollbar=ttk.Scrollbar(table_frame,command=self.table.yview);scrollbar.pack(side='right',fill='y')
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.bind('<Double-1>',lambda e:app.safe(self.samples))
        controls=ttk.Frame(body);controls.pack(fill='x',side='bottom',before=table_frame)
        self.last_changes={}
        row=ttk.Frame(controls);row.pack(fill='x',pady=6)
        self.all_speakers=tk.BooleanVar(value=True)
        ttk.Checkbutton(row,text='Все персонажи (иначе выбранный)',variable=self.all_speakers).pack(side='left')
        ttk.Label(row,text='Образцов на голос:').pack(side='left',padx=(20,5))
        self.limit=tk.StringVar(value='15');ttk.Entry(row,textvariable=self.limit,width=5).pack(side='left')
        self.auto_accept=tk.BooleanVar(value=True)
        ttk.Checkbutton(row,text='Автоматически включать уверенные',variable=self.auto_accept).pack(side='left',padx=18)
        row=ttk.Frame(controls);row.pack(fill='x',pady=4)
        self.cleanup=tk.BooleanVar(value=app.project.voice_cleanup)
        self.cross_language=tk.BooleanVar(value=app.project.allow_cross_language_reference)
        ttk.Checkbutton(row,text='Выделять голос MDX + очищать GTCRN',variable=self.cleanup).pack(side='left')
        ttk.Checkbutton(row,text='Разрешить иностранный референс (возможен акцент)',variable=self.cross_language,
                        command=self.set_policy).pack(side='left',padx=15)
        row=ttk.Frame(controls);row.pack(fill='x',pady=6)
        self.pitch,self.brightness=tk.StringVar(value='0'),tk.StringVar(value='0')
        for title,var in [('Тон, полутонов (−5…+5)',self.pitch),('Яркость, дБ (−8…+8)',self.brightness)]:
            ttk.Label(row,text=title).pack(side='left');ttk.Entry(row,textvariable=var,width=7).pack(side='left',padx=(8,20))
        self.activate=tk.BooleanVar(value=True)
        row=ttk.Frame(controls);row.pack(fill='x',pady=5)
        ttk.Checkbutton(row,text='После «Сохранить голоса» использовать этот вариант в дубляже',variable=self.activate).pack(side='left')
        self.verify_speech=tk.BooleanVar(value=self.project.verify_speech)
        ttk.Checkbutton(row,text='Проверять полный текст ASR (CPU)',variable=self.verify_speech).pack(side='left',padx=15)
        row=ttk.Frame(controls);row.pack(fill='x',pady=6)
        self.add_button(row,'Собрать / дополнить из видео',self.collect)
        self.add_button(row,'Вариант из готовых образцов',self.variant)
        self.add_button(row,'Образцы: правка / удаление',self.samples)
        self.add_button(row,'Исходный профиль',self.original_profile)
        ttk.Label(controls,text='Тестовая фраза (без ускорения под таймкод):').pack(anchor='w',pady=(8,3))
        self.prompt=tk.Text(controls,height=3,wrap='word',bg='#192230',fg='#edf1f7',insertbackground='white',font=('Segoe UI',11))
        self.prompt.pack(fill='x');self.prompt.insert('1.0','Привет! Проверяем голос. Как дела? Осторожно, фургон!')
        row=ttk.Frame(controls);row.pack(fill='x',pady=8)
        self.engine=tk.StringVar(value=app.project.engine)
        ttk.Combobox(row,state='readonly',textvariable=self.engine,values=['f5','cosyvoice','xtts','piper'],width=14).pack(side='left',padx=(0,8))
        self.add_button(row,'Озвучить выбранным голосом',self.test_voice)
        self.add_button(row,'Слушать последний образец',self.listen_sample)
        self.add_button(row,'Стоп',lambda:winsound.PlaySound(None,0),allow_busy=True)
        self.add_button(row,'Создать русский референс',self.make_russian)
        self.info=ttk.Label(controls,text='',wraplength=1050);self.info.pack(anchor='w',pady=5)
        ttk.Label(controls,textvariable=app.status,wraplength=1050,foreground='#85e2bd').pack(anchor='w')
        self.progress=ttk.Progressbar(controls,maximum=1);self.progress.pack(fill='x',pady=5)
        ttk.Button(controls,text='Отменить операцию',command=app.cancel.set).pack(anchor='e')
        self.refresh()
        if app.project.video:self.load_tracks()
        self.timer=self.after(200,self.tick)

    def add_button(self,parent,title,method,allow_busy=False):
        def guarded():
            if self.app.busy and not allow_busy:return
            self.app.safe(method)
        ttk.Button(parent,text=title,command=guarded).pack(side='left',padx=(0,6))

    def tick(self):
        self.progress['value']=self.app.progress['value']
        self.timer=self.after(200,self.tick)

    def destroy(self):
        if hasattr(self,'timer'):self.after_cancel(self.timer)
        super().destroy()

    def close(self):
        if self.app.busy:return
        if self.pending:
            answer=messagebox.askyesnocancel('Голоса','Сохранить изменения голосовой библиотеки?',parent=self)
            if answer is None:return
            if answer:self.save_voices()
            else:
                names=set(self.pending)
                # Restore saved state, including speakers with no saved bank yet.
                for name in names:
                    self.project.voice_samples[name]=[]
                    self.project.voice_variant_selection.pop(name,None)
                    self.project.sample_selection[name]='auto'
                sync_shared_library(self.project)
                self.pending.clear()
        if self.standalone:self.app.close()
        else:self.destroy()

    def mark_pending(self,name):
        self.pending.add(name)
        self.info.configure(text=f'Есть несохранённые голоса: {", ".join(sorted(self.pending))}. Нажмите «Сохранить голоса» для передачи в дубляж.')
        self.refresh()

    def set_policy(self):
        self.project.allow_cross_language_reference=self.cross_language.get()
        self.project.verify_speech=self.verify_speech.get()
        self.project.voice_cleanup=self.cleanup.get()
        self.project.voice_source_language=self.language.get()
        self.refresh()

    def save_voices(self):
        from types import SimpleNamespace
        self.set_policy()
        if not self.pending:
            self.info.configure(text='Нет несохранённых изменений голосов. Настройки записываются кнопкой «Сохранить проект».')
            return
        names=set(self.pending)
        save_library(SimpleNamespace(voice_samples={name:self.project.voice_samples.get(name,[]) for name in names}))
        save_voice_profiles(self.project,names)
        self.pending.clear()
        sync_shared_library(self.app.project)
        self.app.refresh_speakers()
        self.app.dirty=True
        self.info.configure(text='Голоса сохранены: '+', '.join(sorted(names))+'. Дубляж подхватит их автоматически.')

    def refresh(self):
        selected=self.table.selection()
        self.table.delete(*self.table.get_children())
        names=sorted({c.speaker for c in self.project.cues}|set(self.project.voice_samples))
        for name in names:
            bank=self.project.voice_samples.get(name,[])
            variant=self.project.voice_variant_selection.get(name)
            active=sum(s.get('verified',False) and s.get('enabled',False) and (not variant or s.get('variant_profile')==variant) and (self.cross_language.get() or reference_is_russian(s)) for s in bank)
            self.table.insert('','end',iid=name,values=(name,sum(c.speaker==name for c in self.project.cues),len(bank),active,self.last_changes.get(name,'')))
        if selected and selected[0] in names:self.table.selection_set(selected[0])
        elif names:self.table.selection_set(names[0])
        self.file_info.configure(text=f'Проект: {self.project_path or "не сохранён"} · Видео: {self.project.video or "не выбрано"}')

    def speaker(self):
        selected=self.table.selection()
        if not selected:raise ValueError('Выберите персонажа в таблице.')
        return selected[0]

    def load_tracks(self):
        tracks=audio_tracks(self.project.video)
        self.track['values']=tracks
        if tracks:
            index=min(self.project.audio_track,len(tracks)-1)
            self.track.current(index)

    def set_track(self):
        self.project.audio_track=max(0,self.track.current())
        self.project_dirty=True

    def open_project(self):
        if self.pending:raise ValueError('Сначала сохраните голоса или закройте лабораторию с отменой изменений.')
        path=filedialog.askopenfilename(parent=self,filetypes=[('Проект Дубль','*.dub.json')])
        if not path:return
        self.project=Project.load(Path(path));load_library(self.project)
        sync_shared_library(self.project)
        self.project_path=path;self.app.current_index=None;self.app.llm_undo=None
        self.app.range_start.set(self.project.ocr_start)
        self.app.range_end.set(self.project.ocr_end or self.project.duration or 1)
        self.engine.set(self.project.engine)
        self.cross_language.set(self.project.allow_cross_language_reference)
        self.cleanup.set(self.project.voice_cleanup)
        self.language.set(self.project.voice_source_language)
        self.verify_speech.set(self.project.verify_speech)
        self.refresh();self.load_tracks()

    def open_srt(self):
        if self.pending:raise ValueError('Сначала сохраните голоса или закройте лабораторию с отменой изменений.')
        path=filedialog.askopenfilename(parent=self,filetypes=[('SubRip','*.srt')])
        if not path:return
        cues=read_srt(Path(path))
        for c in cues:
            raw=c.text;match=re.match(r'^([^:\n]{1,72}):\s*(.*)$',raw,re.S)
            if match:c.speaker,c.text=match[1].strip(),match[2].strip()
            c.source_text=raw
            if c.speaker not in self.project.voices:
                self.project.genders[c.speaker]='unknown';assign_from_pool(self.project,c.speaker,'unknown')
        self.project.cues=cues;self.project_path=None;self.app.current_index=None
        self.project_dirty=True;self.refresh()

    def choose_video(self):
        path=filedialog.askopenfilename(parent=self,filetypes=[('Видео','*.mkv *.mp4 *.mov *.avi')])
        if path:self.project.video=path;self.project_dirty=True;self.load_tracks();self.refresh()

    def save_project(self):
        path=filedialog.asksaveasfilename(parent=self,defaultextension='.dub.json',initialfile=Path(self.project_path).name if self.project_path else 'voices.dub.json',filetypes=[('Проект Дубль','*.dub.json')])
        if path:self.project.save(Path(path));self.project_path=path;self.project_dirty=False;self.refresh()

    def done(self,result):
        changed=apply_bank_result(self.project,result,activate=self.activate.get(),save=False)
        self.project_dirty=True
        for name in changed:
            rows=result.samples[name]
            self.last_changes[name]=f'+{len(rows)} · включено {sum(s.get("verified",False) for s in rows)} · тон {result.report["pitch"]:+g}'
            self.mark_pending(name)
        if self.winfo_exists():
            self.info.configure(text=f'Подготовлены: {", ".join(changed) or "нет новых образцов"}. Повторов: {result.report["duplicates"]}; отклонено: {len(result.report["rejected"])}. Проверьте и нажмите «Сохранить голоса».')
            self.refresh()
        self.app.status.set(f'Голосовая база: {result.report["added"]} новых · автоматически включено {result.report["automatic"]} · на проверку {result.report["pending"]}')

    def collect(self):
        self.set_track()
        self.set_policy()
        project=copy.deepcopy(self.project)
        speakers=None if self.all_speakers.get() else [self.speaker()]
        options=dict(speakers=speakers,limit=int(self.limit.get()),pitch=float(self.pitch.get().replace(',','.')),
                     brightness=float(self.brightness.get().replace(',','.')),auto_accept=self.auto_accept.get(),
                     cleanup=self.cleanup.get(),
                     language=None if self.language.get()=='auto' else self.language.get())
        self.app.task(lambda cancel,progress:collect_bank(project,cancel,progress,**options),self.done)

    def variant(self):
        project=copy.deepcopy(self.project);speaker=self.speaker()
        pitch,bright=float(self.pitch.get().replace(',','.')),float(self.brightness.get().replace(',','.'))
        self.app.task(lambda cancel,progress:make_variants(project,speaker,pitch,bright,cancel,progress),self.done)

    def samples(self):
        dialog=SampleLibrary(DraftHost(self),self.speaker(),autosave=False,on_change=self.mark_pending);dialog.transient(self)

    def original_profile(self):
        name=self.speaker();self.project.voice_variant_selection.pop(name,None)
        self.project.sample_selection[name]='auto';self.mark_pending(name)
        self.project_dirty=True;self.refresh()

    def listen_sample(self):
        rows=self.project.voice_samples.get(self.speaker(),[])
        if not rows:raise ValueError('Для персонажа пока нет образцов.')
        winsound.PlaySound(rows[-1]['path'],winsound.SND_FILENAME|winsound.SND_ASYNC)

    def test_voice(self):
        self.set_policy()
        speaker=self.speaker();text=self.prompt.get('1.0','end-1c').strip()
        if not text:raise ValueError('Введите тестовую фразу.')
        project=copy.deepcopy(self.project)
        if speaker not in project.voices:assign_from_pool(project,speaker,'unknown')
        engine=self.engine.get();output=Path(self.app.scratch.name)/'voice-lab-test.wav'
        def operation(cancel,progress):
            progress(0,'Синтез тестовой фразы без подгонки темпа…')
            return synthesize_cached(project,Cue(0,30,text,speaker),output,cancel,engine_name=engine,pool=self.app.engine_pool)
        def done(hit):
            winsound.PlaySound(str(output),winsound.SND_FILENAME|winsound.SND_ASYNC)
            self.app.status.set(f'Тест: {speaker} · {engine} · '+('кэш' if hit else 'новый синтез'))
        self.app.task(operation,done)

    def make_russian(self):
        text=self.prompt.get('1.0','end-1c').strip();speaker=self.speaker()
        project=copy.deepcopy(self.project)
        def done(result):
            self.done(result)
            self.info.configure(text='Русский референс подготовлен, но выключен. Прослушайте его, проверьте произношение в «Образцы», затем подтвердите / включите и нажмите «Сохранить голоса».')
            winsound.PlaySound(result.samples[speaker][0]['path'],winsound.SND_FILENAME|winsound.SND_ASYNC)
        self.app.task(lambda cancel,progress:russian_reference(project,speaker,text,cancel,progress,pool=self.app.engine_pool),done)
