"""User-visible disk use, bounded cache policy and explicit cleanup."""
import tkinter as tk
from tkinter import ttk

from .storage import clear_cache, format_bytes, inventory, prune_cache, save_settings, settings

LABELS = {'ocr':'Текст OCR (SQLite)','speech':'Сгенерированные голоса (кэш)',
          'proxies':'Лёгкие видео-превью (прокси)','tests':'Тестовые WAV, видео, отчёты и снимки'}


class CacheDialog(tk.Toplevel):
    def __init__(self,app):
        super().__init__(app)
        self.app = app
        self.title('Кэш и место на диске')
        self.geometry('860x720')
        self.minsize(860,680)
        self.configure(bg='#10151f')
        self.transient(app)
        body = ttk.Frame(self,padding=18)
        body.pack(fill='both',expand=True)
        ttk.Label(body,text='Кэш · очистка и ограничение роста',font=('Segoe UI',14,'bold')).pack(anchor='w',pady=(0,12))
        self.table = ttk.Treeview(body,columns=('kind','files','size'),show='headings',height=5)
        for key,title,width in [('kind','Категория',530),('files','Файлов',90),('size','Занято',150)]:
            self.table.heading(key,text=title)
            self.table.column(key,width=width,stretch=key=='kind')
        self.table.pack(fill='x')
        config = settings()
        row = ttk.Frame(body)
        row.pack(fill='x',pady=14)
        self.limit,self.age = tk.StringVar(value=str(config['limit_mb'])),tk.StringVar(value=str(config['age_days']))
        ttk.Label(row,text='Общий лимит кэшей, МБ').pack(side='left')
        ttk.Entry(row,textvariable=self.limit,width=8).pack(side='left',padx=8)
        ttk.Label(row,text='Удалять старше дней (0 — отключить)').pack(side='left',padx=(12,0))
        ttk.Entry(row,textvariable=self.age,width=6).pack(side='left',padx=8)
        ttk.Button(row,text='Сохранить лимит',command=lambda:app.safe(self.policy)).pack(side='right')
        self.selected = {key:tk.BooleanVar(value=key!='tests') for key in LABELS}
        for key,label in LABELS.items():
            ttk.Checkbutton(body,text=label,variable=self.selected[key]).pack(anchor='w',pady=3)
        ttk.Label(body,text='Автоочистка удаляет старые кэшированные голоса и прокси. OCR-база имеет отдельный лимит до 64 МБ.\nТестовые результаты удаляются только при выборе их категории. Модели, образцы персонажей, проекты и обычные экспорты находятся отдельно.\nПосле очистки кэша повторное распознавание / синтез выполняется заново. Большой полный прокси ограничен выбранным лимитом.',wraplength=810,foreground='#9baec3').pack(anchor='w',pady=13)
        self.info = ttk.Label(body,text='Подсчёт…',wraplength=810)
        self.info.pack(anchor='w')
        row = ttk.Frame(body)
        row.pack(side='bottom',fill='x',pady=(12,0),before=self.table)
        self.controls = row
        ttk.Button(row,text='Очистить отмеченное',command=lambda:app.safe(self.clear)).pack(side='left')
        ttk.Button(row,text='Обновить размеры',command=lambda:app.safe(self.refresh)).pack(side='left',padx=8)
        ttk.Button(row,text='Закрыть',command=self.destroy).pack(side='right')
        self.refresh()

    def show(self,groups):
        if not self.winfo_exists():
            return
        self.table.delete(*self.table.get_children())
        for key,rows in groups.items():
            self.table.insert('','end',values=(LABELS[key],len(rows),format_bytes(sum(size for _,size,_ in rows))))
        cache_size = sum(size for key,rows in groups.items() if key != 'tests' for _,size,_ in rows)
        self.info.configure(text=f'Кэши: {format_bytes(cache_size)} · лимит {settings()["limit_mb"]} МБ. Модели TTS/OCR в этот лимит не входят.')

    def refresh(self):
        if self.app.busy:
            return
        self.app.task(lambda cancel,progress:inventory(),self.show,maintain=False)

    def policy(self):
        if self.app.busy:
            return
        save_settings(int(self.limit.get()),int(self.age.get()))
        protected = [self.app.project.proxy_video] if self.app.project.proxy_video else []
        def operation(cancel,progress):
            prune_cache(protected=protected)
            return inventory()
        self.app.task(operation,self.show,maintain=False)

    def clear(self):
        app = self.app
        if app.busy:
            return
        kinds = [key for key,variable in self.selected.items() if variable.get()]
        if not kinds:
            raise ValueError('Выберите категорию для очистки.')
        app.stop_video()
        decoder = None
        if 'proxies' in kinds:
            decoder,app.decoder = app.decoder,None
        def operation(cancel,progress):
            if decoder is not None:
                decoder.close()
            app.engine_pool.close()
            app.ocr_pool.clear()
            result = clear_cache(kinds)
            return result,inventory()
        def done(data):
            result,groups = data
            if 'proxies' in kinds:
                app.project.proxy_video,app.project.proxy_source = '',[]
                app.displayed_source = None
                app.dirty = True
                app.show_frame()
            self.show(groups)
            message = f'Очищено {result["removed"]} файлов, освобождено {format_bytes(result["freed"])}.'
            if result['skipped']:
                message += f' Занятых / недоступных файлов: {len(result["skipped"])}. Закройте другой экземпляр программы и повторите.'
            app.status.set(message)
            if self.winfo_exists():
                self.info.configure(text=message)
        app.task(operation,done,maintain=False)
