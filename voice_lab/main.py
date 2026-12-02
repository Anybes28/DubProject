import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"dubbing"))
"""Standalone voice laboratory; shares references with the dubbing application."""
from dubstudio.app import Studio
from voice_lab.ui import VoiceLab


if __name__=='__main__':
    app=Studio()
    app.withdraw()
    VoiceLab(app,standalone=True)
    app.mainloop()
