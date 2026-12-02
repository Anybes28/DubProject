"""Apply final edits without a mandatory approval dialog, retaining undo and log."""
import copy
import json
import tkinter as tk
from tkinter import ttk

from .dialogue import assign_from_pool
from .llm import fingerprint


def apply_final_result(app, result):
    app.commit_editor()
    if fingerprint(app.project) != result.report['source_fingerprint']:
        raise ValueError('Субтитры изменились во время обработки. Результат не применён; повторите финальный проход.')
    before = copy.deepcopy(app.project.cues)
    for name in result.report['new_speakers']:
        if name not in app.project.voices:
            app.project.genders[name] = 'unknown'
            assign_from_pool(app.project,name,'unknown')
    app.project.cues = result.cues
    result.report['after_fingerprint'] = fingerprint(app.project)
    app.project.llm_final_log = result.report
    app.llm_undo = (before,fingerprint(app.project))
    app.current_index = None
    app.dirty = True
    app.refresh_speakers()
    app.refresh_table(0 if result.cues else None)
    report = result.report
    app.status.set(f'Финальная LLM: {len(before)} → {len(result.cues)} реплик · правок: {len(report["changes"])} · кадров: {report["frames_sent"]} · спорных: {len(report["skipped"])} · замечаний: {len(report["warnings"])}. Журнал — в LLM-настройках; отмена — «Откат правок».')


def show_final_log(app):
    report = app.project.llm_final_log
    if not report:
        raise ValueError('Финальный проход ещё не выполнялся для этого проекта.')
    window = tk.Toplevel(app)
    window.title('Журнал финальной LLM · сохранён в проекте')
    window.geometry('1050x720')
    body = ttk.Frame(window,padding=12)
    body.pack(fill='both',expand=True)
    state = ' · ОТМЕНЕНО' if report.get('undone') else ''
    ttk.Label(body,text=f'Реплик: {report["before_count"]} → {report["after_count"]} · модель: {report["model"]}{state}').pack(anchor='w',pady=(0,8))
    text = tk.Text(body,wrap='word',bg='#192230',fg='#edf1f7',font=('Segoe UI',11))
    scroll = ttk.Scrollbar(body,command=text.yview)
    scroll.pack(side='right',fill='y')
    text.pack(fill='both',expand=True)
    text.configure(yscrollcommand=scroll.set)
    lines = []
    for warning in report.get('warnings',[]):
        lines.append('ЗАМЕЧАНИЕ: '+warning+'\n')
    for change in report.get('changes',[]):
        lines.append('Исходные №: '+', '.join(str(i+1) for i in change['source_ids']))
        for cue in change['before']:
            lines.append(f'− {cue["start"]:.3f}–{cue["end"]:.3f} {cue["speaker"]}: {cue["text"]}')
        for cue in change['after']:
            lines.append(f'+ {cue["start"]:.3f}–{cue["end"]:.3f} {cue["speaker"]}: {cue["text"]}')
        lines.append('Причина: '+change['reason']+'\n')
    lines.append(f'Дополнительно схлопнуто точных дублей: {report.get("exact_duplicates_removed",0)}')
    if report.get('remaining_latin'):
        lines.append('\nОставшаяся латиница (возможны имена/названия или неуверенный перевод):')
        for cue in report['remaining_latin']:
            lines.append(f'{cue["start"]:.3f}: {cue["text"]}')
    for item in report.get('skipped',[]):
        lines.append('\nСОХРАНЕНО БЕЗ ИЗМЕНЕНИЙ: '+json.dumps(item,ensure_ascii=False))
    text.insert('1.0','\n'.join(lines))
    text.configure(state='disabled')
