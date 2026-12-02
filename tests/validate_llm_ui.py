"""Actual LM Studio through the GUI worker; heartbeat, proposal UI, apply and undo."""
from pathlib import Path
import json
import time

from PIL import ImageGrab

from dubstudio.app import Studio
from dubstudio.llm_ui import LlmDialog, ReviewDialog
from dubstudio.llm import fingerprint
from dubstudio.project import Cue


def main():
    root = Path(__file__).resolve().parent.parent
    out = root/'workspace/validation-upgrade'
    app = Studio()
    try:
        app.project.duration = 9
        app.project.cues = [Cue(1,3,'Привeт ! Как дeла ?','Джейсон',.8),
                            Cue(4,7,'Всё хорoшо. Спасибо !','Лусия',.8)]
        app.project.llm_model = 'qwen/qwen3.5-9b'
        app.refresh_table(0)
        app.update()
        original = fingerprint(app.project)
        dialog = LlmDialog(app)
        dialog.update()
        ImageGrab.grab(window=dialog.winfo_id()).save(out/'llm-settings.png')
        beats = []
        def beat():
            beats.append(time.perf_counter())
            app.after(10,beat)
        beat()
        dialog.run()
        deadline = time.perf_counter()+120
        while app.busy and time.perf_counter() < deadline:
            app.update()
            time.sleep(.005)
        app.update()
        reviews = [child for child in app.winfo_children() if isinstance(child,ReviewDialog)]
        assert len(reviews) == 1,'LLM job did not open the review dialog'
        review = reviews[0]
        review.update()
        assert fingerprint(app.project) == original
        ImageGrab.grab(window=review.winfo_id()).save(out/'llm-review.png')
        gaps = [b-a for a,b in zip(beats,beats[1:])]
        assert max(gaps) < 1,max(gaps)
        review.apply()
        app.update()
        app.undo_llm()
        app.update()
        assert fingerprint(app.project) == original
        report = dict(heartbeat_count=len(beats),max_ui_gap_seconds=max(gaps),actual_lmstudio=True,apply_undo=True)
        (out/'llm-ui-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('PASS',report,flush=True)
    finally:
        app.scratch.cleanup()
        app.destroy()


if __name__ == '__main__':
    main()
