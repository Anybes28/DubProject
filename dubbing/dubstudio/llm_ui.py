"""Optional local LLM setup, side-by-side proposals and one-step reversible apply."""
import copy
from dataclasses import replace
from difflib import SequenceMatcher
import tkinter as tk
from tkinter import ttk

from .llm import LocalClient, apply_proposals, fingerprint, review_subtitles
from .project import DELIVERIES, parse_time, timestamp


class LlmDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title('Локальная LLM · постобработка субтитров')
        self.geometry('900x820')
        self.configure(bg='#10151f')
        self.transient(app)
        body = ttk.Frame(self,padding=18)
        body.pack(fill='both',expand=True)
        ttk.Label(body,text='LM Studio · OCR → проверенные реплики и подсказки подачи',font=('Segoe UI',14,'bold')).pack(anchor='w',pady=(0,12))
        ttk.Label(body,text='В LM Studio загрузите модель и включите Local Server.\nФинальная доводка применяется сразу: объединяет OCR-дубли, очищает мусор и переводит иностранные вставки. Исходные реплики доступны через откат.',wraplength=850).pack(anchor='w',pady=(0,12))
        self.endpoint = tk.StringVar(value=app.project.llm_endpoint)
        self.model = tk.StringVar(value=app.project.llm_model)
        ttk.Label(body,text='Локальный API-адрес').pack(anchor='w')
        ttk.Entry(body,textvariable=self.endpoint).pack(fill='x',pady=(3,9))
        ttk.Label(body,text='Модель (пусто — первая текстовая модель сервера)').pack(anchor='w')
        row = ttk.Frame(body)
        row.pack(fill='x',pady=(3,12))
        self.models = ttk.Combobox(row,textvariable=self.model)
        self.models.pack(side='left',fill='x',expand=True)
        ttk.Button(row,text='Проверить / модели',command=lambda:app.safe(self.check)).pack(side='right',padx=(8,0))
        self.scope = tk.StringVar(value='Диапазон видео' if app.project.video else 'Все реплики')
        ttk.Label(body,text='Что обработать').pack(anchor='w')
        ttk.Combobox(body,state='readonly',textvariable=self.scope,values=['Диапазон видео','Выбранная реплика','Все реплики']).pack(fill='x',pady=(3,12))
        self.final_mode = tk.BooleanVar(value=app.project.llm_final_mode)
        self.translate_foreign = tk.BooleanVar(value=app.project.llm_translate_foreign)
        self.use_frames = tk.BooleanVar(value=app.project.llm_use_frames)
        self.after_ocr = tk.BooleanVar(value=app.project.llm_after_ocr)
        final_row = ttk.Frame(body)
        final_row.pack(fill='x',pady=4)
        ttk.Checkbutton(final_row,text='Финальная доводка · применить без окна ревью',variable=self.final_mode).pack(side='left')
        ttk.Label(final_row,text='Разрыв дублей, с:').pack(side='left',padx=(14,5))
        self.duplicate_gap = tk.StringVar(value=str(app.project.duplicate_gap).replace('.',','))
        ttk.Entry(final_row,textvariable=self.duplicate_gap,width=8).pack(side='left')
        ttk.Checkbutton(body,text='Переводить иностранные вставки на русский (сохранять имена и названия)',variable=self.translate_foreign).pack(anchor='w',pady=4)
        ttk.Checkbutton(body,text='Проверять подозрительные места по кадрам (нужна модель с поддержкой изображений)',variable=self.use_frames).pack(anchor='w',pady=4)
        ttk.Checkbutton(body,text='Автоматически запускать финальную доводку после OCR',variable=self.after_ocr).pack(anchor='w',pady=4)
        self.analyze, self.timing = tk.BooleanVar(value=False),tk.BooleanVar(value=False)
        ttk.Checkbutton(body,text='Старый режим: анализировать паузы и громкость аудиодорожки',variable=self.analyze).pack(anchor='w',pady=4)
        ttk.Checkbutton(body,text='Старый режим: предлагать таймкоды по границам звука',variable=self.timing).pack(anchor='w',pady=4)
        ttk.Label(body,text='Без анализа аудио таймкоды сохраняются. Анализ энергии не отличает речь от музыки и эффектов.\nПодача от текстовой LLM — предположение. CosyVoice использует выбранную метку как инструкцию; подробное описание не произносится. Другие движки метку не используют.',wraplength=850,foreground='#9baec3').pack(anchor='w',pady=14)
        row = ttk.Frame(body)
        row.pack(fill='x',side='bottom')
        ttk.Button(row,text='Обработать субтитры',command=lambda:app.safe(self.run)).pack(side='left')
        ttk.Button(row,text='Сохранить настройки',command=lambda:app.safe(self.save_settings)).pack(side='left',padx=8)
        from .final_ui import show_final_log
        ttk.Button(row,text='Журнал последней доводки',command=lambda:app.safe(lambda:show_final_log(app))).pack(side='left')
        ttk.Button(row,text='Закрыть',command=self.destroy).pack(side='right')

    def save_settings(self):
        LocalClient(self.endpoint.get())
        from .dialogue import collapse_duplicates
        gap = float(self.duplicate_gap.get().strip().replace(',','.'))
        collapse_duplicates([],max_gap=gap)
        project = self.app.project
        project.duplicate_gap = gap
        project.llm_endpoint,project.llm_model = self.endpoint.get().strip(),self.model.get().strip()
        project.llm_final_mode = self.final_mode.get()
        project.llm_translate_foreign = self.translate_foreign.get()
        project.llm_use_frames = self.use_frames.get()
        project.llm_after_ocr = self.after_ocr.get()
        self.app.dirty = True
        self.app.status.set('Настройки LLM применены. Сохраните проект, чтобы оставить их после перезапуска.')

    def check(self):
        if self.app.busy:
            return
        client = LocalClient(self.endpoint.get())
        def done(models):
            if self.winfo_exists():
                self.models['values'] = models
                if not self.model.get() and models:
                    self.model.set(models[0])
            self.app.status.set('LM Studio: '+(', '.join(models) if models else 'нет текстовых моделей'))
        self.app.task(lambda cancel,progress:client.models(cancel),done)

    def run(self):
        app = self.app
        if app.busy:
            return
        app.commit_editor()
        app.sync_settings()
        self.save_settings()
        project = copy.deepcopy(app.project)
        if not project.cues:
            raise ValueError('Сначала распознайте или импортируйте субтитры.')
        if self.scope.get() == 'Выбранная реплика':
            if app.current_index is None:
                raise ValueError('Выберите реплику в таблице.')
            indices = [app.current_index]
        elif self.scope.get() == 'Диапазон видео':
            start,end = app.range_start.get(),app.range_end.get()
            indices = [index for index,cue in enumerate(project.cues) if cue.start < end and cue.end > start]
        else:
            indices = list(range(len(project.cues)))
        if self.final_mode.get():
            if not indices:
                raise ValueError('В выбранном диапазоне нет реплик.')
            self.destroy()
            app.start_final_llm(indices)
            return
        analyze, timing = self.analyze.get(),self.timing.get()
        if analyze and not project.video:
            raise ValueError('Для анализа звука выберите видео и дорожку с речью.')
        if timing and not analyze:
            raise ValueError('Для таймингов включите анализ аудиодорожки.')
        original = fingerprint(project)
        def operation(cancel,progress):
            app.engine_pool.close()
            return review_subtitles(project,indices,cancel,progress,analyze=analyze,allow_timing=timing)
        def done(proposals):
            if self.winfo_exists():
                self.destroy()
            ReviewDialog(app,proposals,original)
            app.status.set(f'LLM: подготовлено {len(proposals)} предложений. Просмотрите изменения.')
        app.task(operation,done)


class ReviewDialog(tk.Toplevel):
    def __init__(self, app, proposals, original):
        super().__init__(app)
        self.app,self.proposals,self.original = app,proposals,original
        self.current = None
        self.title('LLM · сравнение и применение')
        self.geometry('1180x800')
        self.configure(bg='#10151f')
        self.transient(app)
        self.grab_set()
        body = ttk.Frame(self,padding=14)
        body.pack(fill='both',expand=True)
        ttk.Label(body,text='Исходник → предложение · двойной щелчок / Пробел включает правку',font=('Segoe UI',13,'bold')).pack(anchor='w',pady=(0,8))
        ttk.Label(body,text='Изменённое число строк не отменяет результат. Добавления, пропуски и спорные изменения требуют проверки.\nПри изменении структуры весь затронутый пакет изначально выключен: модель могла перенумеровать id.',wraplength=1100,foreground='#9baec3').pack(anchor='w',pady=(0,10))
        frame = ttk.Frame(body)
        frame.pack(fill='both',expand=True)
        columns = ('use','number','action','before','after','delivery')
        self.table = ttk.Treeview(frame,columns=columns,show='headings',selectmode='browse')
        for key,title,width in zip(columns,['Применить','№','Изменение','Исходный текст','Предложение','Подача'],[75,40,105,300,300,120]):
            self.table.heading(key,text=title)
            self.table.column(key,width=width,minwidth=30,stretch=key in ('before','after'))
        self.table.pack(side='left',fill='both',expand=True)
        scroll = ttk.Scrollbar(frame,orient='vertical',command=self.table.yview)
        scroll.pack(side='right',fill='y')
        self.table.configure(yscrollcommand=scroll.set)
        self.table.tag_configure('remove',foreground='#ffaaaa')
        self.table.tag_configure('add',foreground='#85e2bd')
        self.table.tag_configure('warning',foreground='#ffd28b')
        self.table.bind('<<TreeviewSelect>>',lambda event:app.safe(self.select))
        self.table.bind('<Double-1>',lambda event:app.safe(self.toggle))
        self.table.bind('<space>',lambda event:app.safe(self.toggle))
        details = ttk.Frame(body)
        details.pack(fill='x',pady=10)
        self.original_text = ttk.Label(details,text='',wraplength=1100,foreground='#9baec3')
        self.original_text.pack(anchor='w')
        diff = ttk.Frame(details)
        diff.pack(fill='x',pady=6)
        diff.columnconfigure((0,1),weight=1,uniform='diff')
        ttk.Label(diff,text='Было · удалённое выделено красным').grid(row=0,column=0,sticky='w')
        ttk.Label(diff,text='Стало · добавленное выделено зелёным (можно редактировать)').grid(row=0,column=1,sticky='w')
        self.before_text = tk.Text(diff,height=4,width=1,wrap='word',bg='#192230',fg='#edf1f7',font=('Segoe UI',11))
        self.before_text.grid(row=1,column=0,sticky='ew',padx=(0,5))
        self.before_text.configure(state='disabled')
        self.text = tk.Text(diff,height=4,width=1,wrap='word',bg='#192230',fg='#edf1f7',insertbackground='white',font=('Segoe UI',11))
        self.text.grid(row=1,column=1,sticky='ew',padx=(5,0))
        self.text.bind('<KeyRelease>',lambda event:self.highlight_diff() if self.current is not None else None)
        self.before_text.tag_configure('removed',background='#60323b',foreground='#ffe1e1')
        self.text.tag_configure('added',background='#24503f',foreground='#d9ffea')
        row = ttk.Frame(details)
        row.pack(fill='x')
        self.start,self.end,self.speaker,self.delivery = (tk.StringVar() for _ in range(4))
        for title,variable in [('От',self.start),('До',self.end)]:
            ttk.Label(row,text=title).pack(side='left',padx=(0,5))
            ttk.Entry(row,textvariable=variable,width=14).pack(side='left',padx=(0,8))
        ttk.Combobox(row,state='readonly',textvariable=self.speaker,values=sorted(app.project.voices),width=20).pack(side='left',padx=5)
        ttk.Combobox(row,state='readonly',textvariable=self.delivery,values=list(DELIVERIES.values()),width=16).pack(side='left',padx=5)
        self.remove = tk.BooleanVar()
        ttk.Checkbutton(row,text='Удалить реплику',variable=self.remove).pack(side='left',padx=5)
        self.note = ttk.Label(details,text='',wraplength=1100)
        self.note.pack(anchor='w',pady=8)
        self.merge_duplicates = tk.BooleanVar(value=True)
        merge_control = ttk.Frame(body)
        merge_control.pack(anchor='w', pady=(0, 8))
        ttk.Checkbutton(merge_control, text='Схлопнуть одинаковые соседние среди отмеченных',
                        variable=self.merge_duplicates).pack(side='left')
        ttk.Label(merge_control, text='Разрыв, с:').pack(side='left', padx=(14,5))
        self.duplicate_gap = tk.StringVar(value=str(app.project.duplicate_gap).replace('.', ','))
        ttk.Entry(merge_control, textvariable=self.duplicate_gap, width=8).pack(side='left')
        row = ttk.Frame(body)
        row.pack(fill='x')
        ttk.Button(row,text='Сохранить правку и включить',command=lambda:app.safe(self.save)).pack(side='left')
        ttk.Button(row,text='Включить / исключить',command=lambda:app.safe(self.toggle)).pack(side='left',padx=6)
        ttk.Button(row,text='Ответ модели…',command=self.show_raw).pack(side='left')
        ttk.Button(row,text='Применить отмеченные',command=lambda:app.safe(self.apply)).pack(side='right')
        ttk.Button(row,text='Отменить просмотр',command=self.destroy).pack(side='right',padx=6)
        self.info = ttk.Label(body,text='')
        self.info.pack(anchor='w',pady=(8,0))
        # Keep all review controls visible; the scrollable table takes the rest.
        for control in (self.info, row, merge_control, details):
            control.pack_configure(side='bottom', before=frame)
        self.fill_timer = None
        self.fill_rows()
        self.update_info()

    def tags(self,item):
        return ('warning',) if item.error else ('add',) if item.action == 'add' else ('remove',) if item.remove else ()

    def fill_rows(self, offset=0):
        self.fill_timer = None
        for position in range(offset,min(offset+200,len(self.proposals))):
            item = self.proposals[position]
            self.table.insert('','end',iid=str(position),values=self.values(item),tags=self.tags(item))
        if offset == 0 and self.proposals:
            self.table.selection_set('0')
            self.select()
        if offset+200 < len(self.proposals):
            self.fill_timer = self.after(5,lambda:self.fill_rows(offset+200))

    def destroy(self):
        if getattr(self,'fill_timer',None) is not None:
            self.after_cancel(self.fill_timer)
        super().destroy()

    def values(self,item):
        action = 'Ошибка' if item.error else 'Добавление' if item.action == 'add' else 'Пропущена' if item.action == 'missing' else 'Удаление' if item.remove else 'Правка'
        return ('✓' if item.selected else '—',f'+ {item.index+1}' if item.action == 'add' else item.index+1,action,
                '[Нет исходной строки]' if item.action == 'add' else item.before.text,
                '[ОШИБКА · см. ответ модели]' if item.error else '[УДАЛИТЬ]' if item.remove else item.after.text,DELIVERIES[item.after.delivery])

    def update_info(self):
        adds = sum(item.action == 'add' for item in self.proposals)
        missing = sum(item.action == 'missing' for item in self.proposals)
        errors = sum(bool(item.error) for item in self.proposals)
        source_count = len({item.index for item in self.proposals if item.action != 'add'})
        count = len(self.app.project.cues) + sum(item.selected and item.action == 'add' and not item.remove for item in self.proposals) - sum(item.selected and item.action != 'add' and item.remove for item in self.proposals)
        self.info.configure(text=f'Ответ модели: {source_count} → {len(self.proposals)-missing} строк · дополнительных: {adds} · пропущено: {missing} · ошибок: {errors}.\nОтмечено: {sum(item.selected for item in self.proposals)}. Реплик в проекте после применения: {count} (до схлопывания). Отмена — «Откат правок».')

    def highlight_diff(self):
        item = self.proposals[self.current]
        before = '' if item.action == 'add' else item.before.text
        after = '' if self.remove.get() else self.text.get('1.0','end-1c')
        self.before_text.configure(state='normal')
        self.before_text.delete('1.0','end')
        self.before_text.insert('1.0',before)
        self.text.tag_remove('added','1.0','end')
        for op,i,j,a,b in SequenceMatcher(None,before,after,autojunk=len(before)+len(after)>2000).get_opcodes():
            if op in ('delete','replace'):
                self.before_text.tag_add('removed',f'1.0+{i}c',f'1.0+{j}c')
            if op in ('insert','replace'):
                self.text.tag_add('added',f'1.0+{a}c',f'1.0+{b}c')
        self.before_text.configure(state='disabled')

    def show_raw(self):
        if self.current is None:
            return
        item = self.proposals[self.current]
        window = tk.Toplevel(self)
        window.title('Исходный ответ модели · только просмотр')
        window.geometry('800x560')
        text = tk.Text(window,wrap='word',bg='#192230',fg='#edf1f7',font=('Consolas',11))
        text.pack(fill='both',expand=True)
        text.insert('1.0',item.raw_response or item.note)
        text.configure(state='disabled')
        window.transient(self)

    def select(self):
        selection = self.table.selection()
        if not selection:
            return
        if self.current is not None and self.current != int(selection[0]):
            self.save(include=False)
        self.current = int(selection[0])
        item = self.proposals[self.current]
        self.original_text.configure(text=f'Было: {item.before.speaker} · {timestamp(item.before.start)} → {timestamp(item.before.end)}\nСтало: {item.after.speaker} · {timestamp(item.after.start)} → {timestamp(item.after.end)}')
        self.text.delete('1.0','end')
        self.text.insert('1.0',item.after.text)
        self.start.set(timestamp(item.after.start)); self.end.set(timestamp(item.after.end))
        self.speaker.set(item.after.speaker); self.delivery.set(DELIVERIES[item.after.delivery])
        self.remove.set(item.remove)
        self.note.configure(text=f'Уверенность LLM: {item.confidence:.0%}. {item.note[:420]}\nПодача: {item.after.delivery_note[:160]}')
        self.highlight_diff()

    def save(self,include=True):
        if self.current is None:
            return
        item = self.proposals[self.current]
        delivery = next(key for key,label in DELIVERIES.items() if label == self.delivery.get())
        after = replace(item.after,text=self.text.get('1.0','end-1c').strip(),speaker=self.speaker.get(),
                        start=parse_time(self.start.get()),end=parse_time(self.end.get()),delivery=delivery)
        after.validate()
        item.after,item.remove = after,self.remove.get()
        if include:
            item.error = ''
            item.selected = True
        self.table.item(str(self.current),values=self.values(item),tags=self.tags(item))
        self.highlight_diff()
        self.update_info()

    def toggle(self):
        selection = self.table.selection()
        if selection:
            item = self.proposals[int(selection[0])]
            if item.error:
                raise ValueError('Некорректная строка: посмотрите «Ответ модели…», исправьте поля и нажмите «Сохранить правку и включить».')
            item.selected = not item.selected
            self.table.item(selection[0],values=self.values(item))
            self.update_info()

    def apply(self):
        self.save(include=False)
        app = self.app
        app.commit_editor()
        before = copy.deepcopy(app.project.cues)
        gap = float(self.duplicate_gap.get().strip().replace(',', '.'))
        from .dialogue import collapse_duplicates
        collapse_duplicates([], max_gap=gap)
        result = apply_proposals(app.project,self.proposals,self.original,
                                 merge_duplicates=self.merge_duplicates.get(), max_gap=gap)
        deleted = sum(item.selected and item.remove and item.action != 'add' for item in self.proposals)
        added = sum(item.selected and not item.remove and item.action == 'add' for item in self.proposals)
        merged = len(before) + added - deleted - len(result)
        app.project.cues = result
        app.project.duplicate_gap = gap
        app.llm_undo = (before,fingerprint(app.project))
        app.current_index = None
        app.dirty = True
        app.refresh_table(0 if result else None)
        app.status.set(f'LLM: применено {sum(item.selected for item in self.proposals)} правок · добавлено: {added} · удалено: {deleted} · схлопнуто дублей: {merged} · реплик: {len(before)} → {len(result)}.')
        self.destroy()
