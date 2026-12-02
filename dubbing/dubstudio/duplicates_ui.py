"""User-selected subtitle cleanup interval and maximum gap."""
import tkinter as tk
from tkinter import ttk

from .project import parse_time, timestamp


class DuplicateDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title('Схлопывание дублей · диапазон и разрыв')
        self.geometry('660x400')
        self.resizable(False, False)
        self.transient(app)
        self.grab_set()
        body = ttk.Frame(self, padding=18)
        body.pack(fill='both', expand=True)
        ttk.Label(body, text='Где объединять одинаковые реплики', font=('Segoe UI', 13, 'bold')).pack(anchor='w', pady=(0,12))
        self.scope = tk.StringVar(value='Весь проект')
        ttk.Combobox(body, state='readonly', textvariable=self.scope,
                     values=['Весь проект', 'Диапазон маркеров видео', 'Указанный интервал']).pack(fill='x')
        self.start = tk.StringVar(value=timestamp(app.range_start.get()))
        end = app.range_end.get()
        if end <= app.range_start.get():
            end = max((cue.end for cue in app.project.cues), default=app.range_start.get()+1)
        self.end = tk.StringVar(value=timestamp(end))
        row = ttk.Frame(body)
        row.pack(fill='x', pady=14)
        for label, variable in [('От', self.start), ('До', self.end)]:
            ttk.Label(row, text=label).pack(side='left', padx=(0,6))
            entry = ttk.Entry(row, textvariable=variable, width=17)
            entry.pack(side='left', padx=(0,14))
            entry.bind('<KeyRelease>', lambda event:self.scope.set('Указанный интервал'))
        ttk.Label(body, text='Допустимый разрыв между дублями, секунд').pack(anchor='w')
        self.gap = tk.StringVar(value=str(app.project.duplicate_gap).replace('.', ','))
        ttk.Entry(body, textvariable=self.gap, width=12).pack(anchor='w', pady=(5,12))
        ttk.Label(body, text='Объединяются одинаковые реплики одного персонажа с одинаковой подачей.\nПропавшая конечная точка допускается; различия ?, ! и многоточий сохраняются.\nВ интервале обрабатываются только целиком входящие в него реплики.\nРазрыв сохраняется в проекте и используется также после OCR и при LLM-проверке.',
                  wraplength=620).pack(anchor='w')
        row = ttk.Frame(body)
        row.pack(fill='x', side='bottom')
        ttk.Button(row, text='Схлопнуть', command=lambda:app.safe(self.apply)).pack(side='left')
        ttk.Button(row, text='Отмена', command=self.destroy).pack(side='right')

    def apply(self):
        gap = float(self.gap.get().strip().replace(',', '.'))
        interval = None
        if self.scope.get() == 'Диапазон маркеров видео':
            interval = (self.app.range_start.get(), self.app.range_end.get())
        elif self.scope.get() == 'Указанный интервал':
            interval = (parse_time(self.start.get()), parse_time(self.end.get()))
        self.app.collapse_cues(max_gap=gap, time_range=interval)
        self.destroy()
