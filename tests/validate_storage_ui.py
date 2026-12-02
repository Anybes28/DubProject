from pathlib import Path
import time
from PIL import ImageGrab
from dubstudio.app import Studio
from dubstudio.storage_ui import CacheDialog


def main():
    app = Studio()
    try:
        dialog = CacheDialog(app)
        deadline = time.perf_counter()+15
        while app.busy and time.perf_counter() < deadline:
            app.update()
            time.sleep(.005)
        app.update()
        assert len(dialog.table.get_children()) == 4
        assert dialog.controls.winfo_y()+dialog.controls.winfo_height() <= dialog.winfo_height()
        out = Path(__file__).resolve().parent.parent/'workspace/validation-upgrade/cache-manager.png'
        ImageGrab.grab(window=dialog.winfo_id()).save(out)
        dialog.destroy()
        app.ocr_mode.set('Субтитры · быстро')
        app.sync_ocr()
        assert app.project.ocr_mode == 'subtitle'
        print('PASS cache UI and subtitle mode',out,flush=True)
    finally:
        app.scratch.cleanup()
        app.destroy()


if __name__ == '__main__':
    main()
