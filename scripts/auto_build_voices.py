"""Standalone entrypoint; --help lists noninteractive and incremental modes."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'dubbing')]
from voice_lab.autobuild import main

if __name__=='__main__':
    try:
        result=main()
    except KeyboardInterrupt:
        print('\nОстановлено. Успешные голоса сохранены; незавершённые будут доступны для следующей попытки.')
        result=130
    except Exception as error:
        import traceback
        traceback.print_exc()
        result=1
    if '--pause' in sys.argv:input('\nНажмите Enter для закрытия…')
    raise SystemExit(result)
